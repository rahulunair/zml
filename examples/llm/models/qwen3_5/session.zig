const std = @import("std");

const zml = @import("zml");

const inference = @import("inference.zig");
const model = @import("model.zig");

const log = std.log.scoped(.qwen3_5);

pub const Session = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    compiled_model: *inference.CompiledModel,
    prefill: inference.KernelRunner,
    decode: inference.KernelRunner,
    layer_index_buffers: []zml.Buffer,
    kv_cache_buffers: zml.Bufferized(model.KvCache),
    rng_buffers: zml.Bufferized(zml.Tensor.Rng),
    tokenizer: zml.tokenizer.Tokenizer,
    generated_token_slice: zml.Slice,
    seqlen: u32,
    eos_token_id: u32,
    special_tokens: model.Model.SpecialTokens,
    think_start: ?u32,
    think_end: ?u32,
    speculative: ?Speculative,

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        platform: *const zml.Platform,
        tokenizer: zml.tokenizer.Tokenizer,
        compiled_model: *inference.CompiledModel,
        model_buffers: *model.Buffers,
    ) !Session {
        var kv_cache_buffers = try compiled_model.params.kv_cache.initBuffer(io, platform);
        errdefer model.KvCache.deinitBuffer(&kv_cache_buffers);

        const seed: u128 = @intCast(std.Io.Clock.now(.real, io).toNanoseconds());
        var rng_buffers = try zml.Tensor.Rng.init().initBuffer(io, platform, seed);
        errdefer zml.Tensor.Rng.deinitBuffer(&rng_buffers);

        const layer_types = compiled_model.loaded_model.inner.config.text_config.layer_types;
        const layer_index_buffers = try allocator.alloc(zml.Buffer, layer_types.len);
        errdefer allocator.free(layer_index_buffers);
        var initialized_layer_index_buffers: usize = 0;
        errdefer for (layer_index_buffers[0..initialized_layer_index_buffers]) |*buffer| buffer.deinit();
        var full_attention_index: u32 = 0;
        var linear_attention_index: u32 = 0;
        for (layer_index_buffers, layer_types) |*buffer, layer_type| {
            buffer.* = try switch (layer_type) {
                .full_attention => b: {
                    defer full_attention_index += 1;
                    break :b zml.Buffer.scalar(io, platform, full_attention_index, .u32);
                },
                .linear_attention => b: {
                    defer linear_attention_index += 1;
                    break :b zml.Buffer.scalar(io, platform, linear_attention_index, .u32);
                },
            };
            initialized_layer_index_buffers += 1;
        }

        const generated_token_slice = try zml.Slice.alloc(allocator, zml.Shape.init(.{ .b = 1, .s = 1 }, .u32));
        errdefer generated_token_slice.free(allocator);

        var prefill = try inference.KernelRunner.init(allocator, &compiled_model.prefill, model_buffers);
        errdefer prefill.deinit(allocator);
        var decode = try inference.KernelRunner.init(allocator, &compiled_model.decode, model_buffers);
        errdefer decode.deinit(allocator);
        const speculative: ?Speculative = if (compiled_model.speculative) |*exe|
            try .init(allocator, io, platform, exe, compiled_model.params, model_buffers)
        else
            null;

        return .{
            .allocator = allocator,
            .io = io,
            .platform = platform,
            .compiled_model = compiled_model,
            .prefill = prefill,
            .decode = decode,
            .layer_index_buffers = layer_index_buffers,
            .kv_cache_buffers = kv_cache_buffers,
            .rng_buffers = rng_buffers,
            .tokenizer = tokenizer,
            .generated_token_slice = generated_token_slice,
            .seqlen = compiled_model.params.seqlen,
            .eos_token_id = compiled_model.loaded_model.inner.special_tokens.end_of_text_token_id,
            .special_tokens = compiled_model.loaded_model.inner.special_tokens,
            .think_start = tokenizer.tokenId("<think>"),
            .think_end = tokenizer.tokenId("</think>"),
            .speculative = speculative,
        };
    }

    pub fn deinit(self: *Session) void {
        if (self.speculative) |*speculative| speculative.deinit(self.allocator);
        self.prefill.deinit(self.allocator);
        self.decode.deinit(self.allocator);
        for (self.layer_index_buffers) |*buffer| buffer.deinit();
        self.allocator.free(self.layer_index_buffers);
        model.KvCache.deinitBuffer(&self.kv_cache_buffers);
        zml.Tensor.Rng.deinitBuffer(&self.rng_buffers);
        self.generated_token_slice.free(self.allocator);
    }

    pub fn tokenizePrompt(self: *const Session, allocator: std.mem.Allocator, prompt: []const u8) ![]const u32 {
        return tokenizeChatPrompt(allocator, self.tokenizer, prompt, self.special_tokens, true);
    }

    pub fn tokenizeTurn(self: *const Session, allocator: std.mem.Allocator, prompt: []const u8) ![]const u32 {
        return tokenizeChatPrompt(allocator, self.tokenizer, prompt, self.special_tokens, false);
    }

    pub fn runPrefill(self: *Session, all_tokens: []const u32) !void {
        const prefill_tokens_shape = zml.Shape.init(.{ .b = 1, .s = self.seqlen }, .u32);
        const prefill_tokens_slice = try zml.Slice.alloc(self.allocator, prefill_tokens_shape);
        defer prefill_tokens_slice.free(self.allocator);
        @memset(prefill_tokens_slice.items(u32), 0);
        @memcpy(prefill_tokens_slice.items(u32)[0..all_tokens.len], all_tokens);

        var prefill_tokens_buffer = try zml.Buffer.fromSlice(self.io, self.platform, prefill_tokens_slice);
        defer prefill_tokens_buffer.deinit();

        var prefill_token_index_buffer = try zml.Buffer.scalar(self.io, self.platform, @as(u32, 0), .u32);
        defer prefill_token_index_buffer.deinit();
        var active_length_buffer = try zml.Buffer.scalar(self.io, self.platform, @as(u32, @intCast(all_tokens.len)), .u32);
        defer active_length_buffer.deinit();

        var hidden_buffer: zml.Buffer = undefined;
        var next_token_buffer: zml.Buffer = undefined;
        inference.run(&self.prefill, .{
            .io = self.io,
            .hidden_out = if (self.speculative != null) &hidden_buffer else null,
            .tokens_buf = &prefill_tokens_buffer,
            .next_token_buf = &next_token_buffer,
            .token_index_buf = &prefill_token_index_buffer,
            .active_length_buf = &active_length_buffer,
            .kv_cache_buffers = &self.kv_cache_buffers,
            .rng_buffers = &self.rng_buffers,
        }, self.layer_index_buffers);

        defer next_token_buffer.deinit();
        try next_token_buffer.toSlice(self.io, self.generated_token_slice);

        if (self.speculative) |*speculative| {
            defer hidden_buffer.deinit();
            // The draft head reads the hidden state at each position with the token after it.
            const draft_tokens = prefill_tokens_slice.items(u32);
            @memmove(draft_tokens[0 .. all_tokens.len - 1], all_tokens[1..]);
            draft_tokens[all_tokens.len - 1] = self.generated_token_slice.items(u32)[0];
            var draft_tokens_buffer = try zml.Buffer.fromSlice(self.io, self.platform, prefill_tokens_slice);
            defer draft_tokens_buffer.deinit();
            try speculative.draft(self, .{ .head = &speculative.draft_prefill, .embed = &self.prefill.embed }, hidden_buffer, draft_tokens_buffer, 0, @intCast(all_tokens.len));
        }
    }

    pub fn runDecode(self: *Session, all_tokens: *std.ArrayList(u32), stdout: *std.Io.Writer) !void {
        var decoder = try self.tokenizer.decoder();
        defer decoder.deinit();

        const out_tokens_buffer: []u8 = try self.allocator.alloc(u8, 1024);
        defer self.allocator.free(out_tokens_buffer);

        var output: Output = .{ .session = self, .decoder = &decoder, .text = out_tokens_buffer, .stdout = stdout, .all_tokens = all_tokens };
        if (self.speculative) |*speculative| {
            try speculative.decode(self, &output);
        } else {
            try self.decodeTokens(&output);
        }

        try stdout.writeAll(try decoder.finalize(out_tokens_buffer));
        try stdout.flush();
    }

    fn decodeTokens(self: *Session, output: *Output) !void {
        var current_token_buffer = try zml.Buffer.fromSlice(self.io, self.platform, self.generated_token_slice);
        defer current_token_buffer.deinit();

        var token_index_buffer = try zml.Buffer.scalar(self.io, self.platform, @as(u32, @intCast(output.all_tokens.items.len)), .u32);
        defer token_index_buffer.deinit();
        var active_length_buffer = try zml.Buffer.scalar(self.io, self.platform, @as(u32, 1), .u32);
        defer active_length_buffer.deinit();

        while (try output.emit(self.generated_token_slice.items(u32)[0])) {
            inference.run(&self.decode, .{
                .io = self.io,
                .tokens_buf = &current_token_buffer,
                .next_token_buf = &current_token_buffer,
                .token_index_buf = &token_index_buffer,
                .active_length_buf = &active_length_buffer,
                .kv_cache_buffers = &self.kv_cache_buffers,
                .rng_buffers = &self.rng_buffers,
            }, self.layer_index_buffers);

            try current_token_buffer.toSlice(self.io, self.generated_token_slice);
        }
    }
};

/// Streams generated tokens and records them in the conversation.
const Output = struct {
    session: *const Session,
    decoder: *zml.tokenizer.Tokenizer.Decoder,
    text: []u8,
    stdout: *std.Io.Writer,
    all_tokens: *std.ArrayList(u32),

    /// Returns whether generation goes on after `token_id`.
    fn emit(self: *Output, token_id: u32) !bool {
        const session = self.session;
        if (token_id == session.eos_token_id) return false;

        const token = try self.decoder.feedOne(token_id, self.text);
        if (session.think_start) |think_start| if (token_id == think_start) {
            try self.stdout.writeAll("\x1b[2m");
        };
        try self.stdout.writeAll(token);
        if (session.think_end) |think_end| if (token_id == think_end) {
            try self.stdout.writeAll("\x1b[0m");
        };
        try self.stdout.flush();

        try self.all_tokens.append(session.allocator, token_id);
        return self.all_tokens.items.len < session.seqlen;
    }
};

/// Decodes several tokens per step: the multi-token prediction head drafts tokens, the model
/// samples after each of them in one verification, and the drafts that match its samples are
/// kept. The output is what the model would sample without drafts.
const Speculative = struct {
    exe: *const inference.SpeculativeExe,
    verify: inference.VerifyRunner,
    select: zml.FnExe(model.KvCache.GatedDeltaNetSteps.select).Runner(.{}),
    draft_prefill: inference.DraftRunner,
    draft_verified: inference.DraftRunner,
    draft_next: inference.DraftRunner,
    draft_cache_buffers: zml.Bufferized(model.KvCache.SelfAttnCache),
    steps_buffers: zml.Bufferized(model.KvCache.GatedDeltaNetSteps),
    /// The last sampled token then the drafts after it: the input of the next verification.
    verify_tokens: zml.Slice,
    /// The model's sample after each verified token.
    sampled_tokens: zml.Slice,
    draft_token_slice: zml.Slice,
    verifications: u64 = 0,
    accepted_drafts: u64 = 0,

    fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        platform: *const zml.Platform,
        exe: *const inference.SpeculativeExe,
        params: inference.CompilationParameters,
        buffers: *const model.Buffers,
    ) !Speculative {
        const mtp_buffers = buffers.mtp orelse return error.MissingMtpLayer;
        var verify = try inference.VerifyRunner.init(allocator, &exe.verify, buffers);
        errdefer verify.deinit(allocator);
        var select = try exe.select.runner(allocator);
        errdefer select.deinit(allocator);
        var draft_prefill = try inference.initDraftRunner(allocator, &exe.draft_prefill, buffers, buffers.text_model.norm);
        errdefer draft_prefill.deinit(allocator);
        var draft_verified = try inference.initDraftRunner(allocator, &exe.draft_verified, buffers, buffers.text_model.norm);
        errdefer draft_verified.deinit(allocator);
        var draft_next = try inference.initDraftRunner(allocator, &exe.draft_next, buffers, mtp_buffers.norm);
        errdefer draft_next.deinit(allocator);
        var draft_cache_buffers = try params.draft_cache.initBuffer(io, platform);
        errdefer model.KvCache.SelfAttnCache.deinitBuffer(&draft_cache_buffers);
        var steps_buffers = try params.verify_steps.initBuffer(io, platform);
        errdefer model.KvCache.GatedDeltaNetSteps.deinitBuffer(&steps_buffers);

        const verify_tokens = try zml.Slice.alloc(allocator, zml.Shape.init(.{ .b = 1, .s = params.verifyLength() }, .u32));
        errdefer verify_tokens.free(allocator);
        const sampled_tokens = try zml.Slice.alloc(allocator, verify_tokens.shape);
        errdefer sampled_tokens.free(allocator);
        const draft_token_slice = try zml.Slice.alloc(allocator, zml.Shape.init(.{ .b = 1, .s = 1 }, .u32));

        return .{
            .exe = exe,
            .verify = verify,
            .select = select,
            .draft_prefill = draft_prefill,
            .draft_verified = draft_verified,
            .draft_next = draft_next,
            .draft_cache_buffers = draft_cache_buffers,
            .steps_buffers = steps_buffers,
            .verify_tokens = verify_tokens,
            .sampled_tokens = sampled_tokens,
            .draft_token_slice = draft_token_slice,
        };
    }

    fn deinit(self: *Speculative, allocator: std.mem.Allocator) void {
        self.verify.deinit(allocator);
        self.select.deinit(allocator);
        self.draft_prefill.deinit(allocator);
        self.draft_verified.deinit(allocator);
        self.draft_next.deinit(allocator);
        model.KvCache.SelfAttnCache.deinitBuffer(&self.draft_cache_buffers);
        model.KvCache.GatedDeltaNetSteps.deinitBuffer(&self.steps_buffers);
        self.verify_tokens.free(allocator);
        self.sampled_tokens.free(allocator);
        self.draft_token_slice.free(allocator);
    }

    fn drafts(self: *Speculative) []u32 {
        return self.verify_tokens.items(u32)[1..];
    }

    const EmbedRunner = zml.FnExe(model.EmbedTokens.forward).Runner(.{.embedding});

    const FirstDraft = struct {
        head: *inference.DraftRunner,
        /// Embeds tokens shaped like the head's `hidden`.
        embed: *EmbedRunner,
    };

    fn embed(runner: *EmbedRunner, io: std.Io, tokens: zml.Buffer) zml.Buffer {
        var embedded: zml.Buffer = undefined;
        runner.run(io, .{ .inputs = .{ .tokens = tokens }, .outputs = .{ .hidden = &embedded } }, .{});
        return embedded;
    }

    /// Drafts the tokens after `active_length` positions from `token_index`: the first from the
    /// model's `hidden` states, each next one from the head's own hidden state.
    fn draft(self: *Speculative, session: *Session, first: FirstDraft, hidden: zml.Buffer, tokens: zml.Buffer, token_index: u32, active_length: u32) !void {
        const io = session.io;
        var token_index_buffer = try zml.Buffer.scalar(io, session.platform, token_index, .u32);
        defer token_index_buffer.deinit();
        var active_length_buffer = try zml.Buffer.scalar(io, session.platform, active_length, .u32);
        defer active_length_buffer.deinit();
        var one_buffer = try zml.Buffer.scalar(io, session.platform, @as(u32, 1), .u32);
        defer one_buffer.deinit();

        const drafted = self.drafts();
        const token_buffers = try session.allocator.alloc(zml.Buffer, drafted.len);
        defer session.allocator.free(token_buffers);
        var token_buffer_count: usize = 0;
        defer for (token_buffers[0..token_buffer_count]) |*buffer| buffer.deinit();

        const cache = &self.draft_cache_buffers;
        var draft_hidden: zml.Buffer = undefined;
        var embedded = embed(first.embed, io, tokens);
        defer embedded.deinit();
        first.head.run(io, .{
            .inputs = .{
                .hidden = hidden,
                .embedded = embedded,
                .token_index = token_index_buffer,
                .active_length = active_length_buffer,
                .cache = cache.*,
                .rng = session.rng_buffers,
            },
            .outputs = .{ .tokens = &token_buffers[0], .hidden = &draft_hidden, .k = &cache.k, .v = &cache.v, .rng = &session.rng_buffers },
        }, .{});
        token_buffer_count = 1;
        defer draft_hidden.deinit();

        const last_position = token_index + active_length - 1;
        for (1..drafted.len) |i| {
            var position_buffer = try zml.Buffer.scalar(io, session.platform, last_position + @as(u32, @intCast(i)), .u32);
            defer position_buffer.deinit();
            var previous_embedded = embed(&session.decode.embed, io, token_buffers[i - 1]);
            defer previous_embedded.deinit();
            var next_hidden: zml.Buffer = undefined;
            self.draft_next.run(io, .{
                .inputs = .{
                    .hidden = draft_hidden,
                    .embedded = previous_embedded,
                    .token_index = position_buffer,
                    .active_length = one_buffer,
                    .cache = cache.*,
                    .rng = session.rng_buffers,
                },
                .outputs = .{ .tokens = &token_buffers[i], .hidden = &next_hidden, .k = &cache.k, .v = &cache.v, .rng = &session.rng_buffers },
            }, .{});
            token_buffer_count += 1;
            draft_hidden.deinit();
            draft_hidden = next_hidden;
        }

        // Read the drafts once they are all queued, so the device never waits for the host.
        for (token_buffers, drafted) |*buffer, *token| {
            try buffer.toSlice(io, self.draft_token_slice);
            token.* = self.draft_token_slice.items(u32)[0];
        }
    }

    fn decode(self: *Speculative, session: *Session, output: *Output) !void {
        const io = session.io;
        const drafted = self.drafts();
        self.verifications = 0;
        self.accepted_drafts = 0;
        var last_token = session.generated_token_slice.items(u32)[0];
        generation: while (try output.emit(last_token)) {
            // The cache holds every token before `last_token`.
            const token_index: u32 = @intCast(output.all_tokens.items.len - 1);
            self.verify_tokens.items(u32)[0] = last_token;
            var tokens_buffer = try zml.Buffer.fromSlice(io, session.platform, self.verify_tokens);
            defer tokens_buffer.deinit();
            var token_index_buffer = try zml.Buffer.scalar(io, session.platform, token_index, .u32);
            defer token_index_buffer.deinit();

            var sampled_buffer: zml.Buffer = undefined;
            var hidden_buffer: zml.Buffer = undefined;
            inference.runVerify(&self.verify, .{
                .io = io,
                .tokens_buf = &tokens_buffer,
                .token_index_buf = &token_index_buffer,
                .sampled_tokens_out = &sampled_buffer,
                .hidden_out = &hidden_buffer,
                .kv_cache_buffers = &session.kv_cache_buffers,
                .steps_buffers = &self.steps_buffers,
                .rng_buffers = &session.rng_buffers,
            }, session.layer_index_buffers);
            defer sampled_buffer.deinit();
            defer hidden_buffer.deinit();
            try sampled_buffer.toSlice(io, self.sampled_tokens);

            const sampled = self.sampled_tokens.items(u32);
            var accepted: u32 = 0;
            while (accepted < drafted.len and drafted[accepted] == sampled[accepted]) accepted += 1;
            self.verifications += 1;
            self.accepted_drafts += accepted;

            var step_buffer = try zml.Buffer.scalar(io, session.platform, accepted, .u32);
            defer step_buffer.deinit();
            const gated_delta_net = &session.kv_cache_buffers.gated_delta_net;
            self.select.run(io, .{
                .inputs = .{
                    .steps = self.steps_buffers,
                    .conv_state = gated_delta_net.conv_state,
                    .recurrent_state = gated_delta_net.recurrent_state,
                    .step = step_buffer,
                },
                .outputs = .{ .conv_state = &gated_delta_net.conv_state, .recurrent_state = &gated_delta_net.recurrent_state },
            }, .{});

            // The model's samples follow the accepted drafts, so they are the draft head's tokens.
            try self.draft(session, .{ .head = &self.draft_verified, .embed = &self.verify.embed }, hidden_buffer, sampled_buffer, token_index, accepted + 1);

            for (sampled[0..accepted]) |token_id| {
                if (!try output.emit(token_id)) break :generation;
            }
            last_token = sampled[accepted];
        }

        if (self.verifications > 0) {
            log.info("Accepted {d} of {d} drafted tokens, {d:.2} tokens per verification", .{
                self.accepted_drafts,
                self.verifications * drafted.len,
                @as(f64, @floatFromInt(self.verifications + self.accepted_drafts)) / @as(f64, @floatFromInt(self.verifications)),
            });
        }
    }
};

fn tokenizeChatPrompt(
    allocator: std.mem.Allocator,
    tokenizer: zml.tokenizer.Tokenizer,
    prompt: []const u8,
    special_tokens: model.Model.SpecialTokens,
    is_first_turn: bool,
) ![]const u32 {
    var encoder = try tokenizer.encoder();
    defer encoder.deinit();

    const im_start = tokenizer.tokenId("<|im_start|>") orelse special_tokens.im_start_token_id;
    const im_end = tokenizer.tokenId("<|im_end|>") orelse special_tokens.im_end_token_id;
    const newline = tokenizer.tokenId("\\n") orelse return error.NoSuchToken;

    var tokens: std.ArrayList(u32) = try .initCapacity(allocator, 32);
    if (!is_first_turn) {
        try tokens.appendSlice(allocator, &.{ im_end, newline });
    }

    try tokens.append(allocator, im_start);
    const user_tokens = try encoder.encodeAlloc(allocator, "user\n");
    defer allocator.free(user_tokens);
    try tokens.appendSlice(allocator, user_tokens);
    const prompt_tokens = try encoder.encodeAlloc(allocator, prompt);
    defer allocator.free(prompt_tokens);
    try tokens.appendSlice(allocator, prompt_tokens);
    try tokens.appendSlice(allocator, &.{ im_end, newline, im_start });
    const assistant_tokens = try encoder.encodeAlloc(allocator, "assistant\n");
    defer allocator.free(assistant_tokens);
    try tokens.appendSlice(allocator, assistant_tokens);

    return tokens.toOwnedSlice(allocator);
}
