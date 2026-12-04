const std = @import("std");

const zml = @import("zml");

const common = @import("../common.zig");
const model = @import("model.zig");

const log = std.log.scoped(.qwen3_5);
const Phase = common.Phase;

pub const CompilationParameters = struct {
    prefill_tokens: zml.Tensor,
    decode_tokens: zml.Tensor,
    token_index: zml.Tensor,
    kv_cache: model.KvCache,
    rng: zml.Tensor.Rng,
    seqlen: u32,
    meshes: common.Meshes,
    /// Tokens drafted per step, 0 without speculative decoding.
    draft_tokens: u32,
    /// The multi-token prediction layer's cache, when drafting.
    draft_cache: model.KvCache.SelfAttnCache,
    /// The linear attention states after each verified token, when drafting.
    verify_steps: model.KvCache.GatedDeltaNetSteps,

    pub fn init(mdl: model.Model, config: model.Config, seqlen: u32, meshes: common.Meshes) CompilationParameters {
        const dtype = mdl.text_model.embed_tokens.weight.dtype();
        const draft_tokens = mdl.gen_options.draft_tokens;
        // A verification writes the cache up to `draft_tokens` positions past the last token, and
        // drafting writes the draft cache up to `draft_tokens` more.
        const kv_cache: model.KvCache = .init(config, 1, seqlen + draft_tokens, dtype, .f32, meshes.model);
        return .{
            .prefill_tokens = .init(.{ .b = 1, .s = seqlen }, .u32),
            .decode_tokens = .init(.{ .b = 1, .s = 1 }, .u32),
            .token_index = .init(.{}, .u32),
            .kv_cache = kv_cache,
            .rng = .init(),
            .seqlen = seqlen,
            .meshes = meshes,
            .draft_tokens = draft_tokens,
            .draft_cache = .initLayers(config, 1, 1, seqlen + 2 * draft_tokens, dtype, meshes.model),
            .verify_steps = .init(kv_cache.gated_delta_net, draft_tokens + 1),
        };
    }

    pub fn verifyLength(self: CompilationParameters) u32 {
        return self.draft_tokens + 1;
    }
};

pub const CompilationOptions = CompilationParameters;

pub const Args = struct {
    io: std.Io,
    /// Receives the hidden states that the sampler reads, instead of freeing them.
    hidden_out: ?*zml.Buffer = null,
    tokens_buf: *zml.Buffer,
    next_token_buf: *zml.Buffer,
    token_index_buf: *zml.Buffer,
    active_length_buf: *zml.Buffer,
    kv_cache_buffers: *zml.Bufferized(model.KvCache),
    rng_buffers: *zml.Bufferized(zml.Tensor.Rng),
};

pub const CompiledModel = struct {
    loaded_model: *const model.LoadedModel,
    prefill: KernelExe,
    decode: KernelExe,
    speculative: ?SpeculativeExe,
    params: CompilationParameters,

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        platform: *const zml.Platform,
        loaded_model: *const model.LoadedModel,
        qwen_model: model.Model,
        parameters: CompilationParameters,
        progress: *std.Progress.Node,
    ) !CompiledModel {
        const prefill = try compileKernel(allocator, io, platform, qwen_model, parameters, @intCast(parameters.prefill_tokens.dim(.s)), .prefill, progress);
        errdefer prefill.deinit();
        const decode = try compileKernel(allocator, io, platform, qwen_model, parameters, @intCast(parameters.decode_tokens.dim(.s)), .decode, progress);
        errdefer decode.deinit();
        const speculative: ?SpeculativeExe = if (parameters.draft_tokens > 0)
            try .compile(allocator, io, platform, qwen_model, parameters, progress)
        else
            null;
        return .{
            .loaded_model = loaded_model,
            .prefill = prefill,
            .decode = decode,
            .speculative = speculative,
            .params = parameters,
        };
    }

    pub fn deinit(self: *CompiledModel) void {
        self.prefill.deinit();
        self.decode.deinit();
        if (self.speculative) |*speculative| speculative.deinit();
    }
};

/// Speculative decoding: the multi-token prediction head drafts tokens, and the model checks
/// them all in one step, keeping the drafts that match its own samples.
pub const SpeculativeExe = struct {
    verify: VerifyExe,
    /// Keeps the linear attention states after the last accepted token.
    select: zml.FnExe(model.KvCache.GatedDeltaNetSteps.select),
    /// Drafts the first token after a prefill, over the whole prompt.
    draft_prefill: zml.FnExe(model.Mtp.draft),
    /// Drafts the first token after a verification, over the verified tokens.
    draft_verified: zml.FnExe(model.Mtp.draft),
    /// Drafts each following token.
    draft_next: zml.FnExe(model.Mtp.draft),

    fn compile(
        allocator: std.mem.Allocator,
        io: std.Io,
        platform: *const zml.Platform,
        qwen_model: model.Model,
        parameters: CompilationParameters,
        progress: *std.Progress.Node,
    ) !SpeculativeExe {
        const verify_length = parameters.verifyLength();
        const verify = try compileVerify(allocator, io, platform, qwen_model, parameters, verify_length, progress);
        errdefer verify.deinit();
        const select = try compileSelect(allocator, io, platform, parameters, progress);
        errdefer select.deinit();
        const draft_prefill = try compileDraft(allocator, io, platform, qwen_model, parameters, parameters.seqlen, .prefill, progress);
        errdefer draft_prefill.deinit();
        const draft_verified = try compileDraft(allocator, io, platform, qwen_model, parameters, verify_length, .verify, progress);
        errdefer draft_verified.deinit();
        const draft_next = try compileDraft(allocator, io, platform, qwen_model, parameters, 1, .decode, progress);
        return .{
            .verify = verify,
            .select = select,
            .draft_prefill = draft_prefill,
            .draft_verified = draft_verified,
            .draft_next = draft_next,
        };
    }

    pub fn deinit(self: *const SpeculativeExe) void {
        self.verify.deinit();
        self.select.deinit();
        self.draft_prefill.deinit();
        self.draft_verified.deinit();
        self.draft_next.deinit();
    }
};

pub const Inference = CompiledModel;

pub const KernelExe = LayersExe(model.TransformerLayer.forwardLinearAttn, model.Sampler.sampleTokens);
pub const KernelRunner = LayersRunner(KernelExe);
/// Runs the model over the drafted tokens, keeping the linear attention state after each.
pub const VerifyExe = LayersExe(model.TransformerLayer.forwardLinearAttnSteps, model.Sampler.sampleEveryToken);
pub const VerifyRunner = LayersRunner(VerifyExe);

/// The executables of one pass through the model, shared by all layers of a type.
fn LayersExe(comptime linear_attention_fn: anytype, comptime sample_fn: anytype) type {
    return struct {
        embed: zml.FnExe(model.EmbedTokens.forward),
        full_attention: zml.FnExe(model.TransformerLayer.forwardSelfAttn),
        linear_attention: LinearAttention,
        sample: Sample,

        pub const LinearAttention = zml.FnExe(linear_attention_fn);
        pub const Sample = zml.FnExe(sample_fn);

        pub fn deinit(self: *const @This()) void {
            self.embed.deinit();
            self.full_attention.deinit();
            self.linear_attention.deinit();
            self.sample.deinit();
        }
    };
}

fn LayersRunner(comptime Exe: type) type {
    return struct {
        embed: zml.FnExe(model.EmbedTokens.forward).Runner(.{.embedding}),
        layers: []LayerRunner,
        sample: Exe.Sample.Runner(.{.sampler}),

        const Self = @This();

        pub const LayerRunner = union(enum) {
            full_attention: zml.FnExe(model.TransformerLayer.forwardSelfAttn).Runner(.{.layer}),
            linear_attention: Exe.LinearAttention.Runner(.{.layer}),

            pub fn deinit(self: *LayerRunner, allocator: std.mem.Allocator) void {
                switch (self.*) {
                    inline else => |*runner| runner.deinit(allocator),
                }
            }
        };

        pub fn init(allocator: std.mem.Allocator, exe: *const Exe, buffers: *const model.Buffers) !Self {
            var embed = try zml.FnExe(model.EmbedTokens.forward).Runner(.{.embedding}).init(&exe.embed, allocator, .{
                .embedding = .{ .embed_tokens = buffers.text_model.embed_tokens },
            });
            errdefer embed.deinit(allocator);

            const layers = try allocator.alloc(LayerRunner, buffers.text_model.layers.len);
            errdefer allocator.free(layers);
            var initialized_layers: usize = 0;
            errdefer for (layers[0..initialized_layers]) |*layer| layer.deinit(allocator);
            for (layers, buffers.text_model.layers) |*layer, layer_buffers| {
                layer.* = switch (layer_buffers.attn) {
                    .full_attention => .{ .full_attention = try zml.FnExe(model.TransformerLayer.forwardSelfAttn).Runner(.{.layer}).init(
                        &exe.full_attention,
                        allocator,
                        .{ .layer = layer_buffers },
                    ) },
                    .linear_attention => .{ .linear_attention = try Exe.LinearAttention.Runner(.{.layer}).init(
                        &exe.linear_attention,
                        allocator,
                        .{ .layer = layer_buffers },
                    ) },
                };
                initialized_layers += 1;
            }

            var sample = try Exe.Sample.Runner(.{.sampler}).init(&exe.sample, allocator, .{
                .sampler = .{
                    .norm = buffers.text_model.norm,
                    .lm_head = buffers.lm_head,
                },
            });
            errdefer sample.deinit(allocator);

            return .{ .embed = embed, .layers = layers, .sample = sample };
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            self.embed.deinit(allocator);
            for (self.layers) |*layer| layer.deinit(allocator);
            allocator.free(self.layers);
            self.sample.deinit(allocator);
        }
    };
}

pub const DraftRunner = zml.FnExe(model.Mtp.draft).Runner(.{ .block, .hidden_norm, .sampler });

/// `hidden_norm` is the model's final norm when drafting from its hidden states, and the
/// head's own norm when drafting from the previous draft.
pub fn initDraftRunner(allocator: std.mem.Allocator, exe: *const zml.FnExe(model.Mtp.draft), buffers: *const model.Buffers, hidden_norm: zml.Bufferized(model.RmsNorm)) !DraftRunner {
    const mtp = buffers.mtp.?;
    return DraftRunner.init(exe, allocator, .{
        .block = mtp.block,
        .hidden_norm = hidden_norm,
        .sampler = .{ .norm = mtp.norm, .lm_head = buffers.lm_head },
    });
}

pub fn run(runner: *KernelRunner, args: Args, layer_index_buffers: []const zml.Buffer) void {
    var hidden_buffer: zml.Buffer = undefined;
    runner.embed.run(args.io, .{
        .inputs = .{
            .tokens = args.tokens_buf.*,
        },
        .outputs = .{ .hidden = &hidden_buffer },
    }, .{});
    defer if (args.hidden_out) |hidden_out| {
        hidden_out.* = hidden_buffer;
    } else hidden_buffer.deinit();

    for (runner.layers, layer_index_buffers) |*layer_runner, layer_index_buffer| {
        switch (layer_runner.*) {
            .full_attention => |*layer| {
                const cache = &args.kv_cache_buffers.self_attn;
                layer.run(args.io, .{
                    .inputs = .{
                        .hidden = hidden_buffer,
                        .token_index = args.token_index_buf.*,
                        .cache = .{ .k = cache.k, .v = cache.v, .layer_index = layer_index_buffer },
                    },
                    .outputs = .{ .hidden = &hidden_buffer, .k = &cache.k, .v = &cache.v },
                }, .{});
            },
            .linear_attention => |*layer| {
                const cache = &args.kv_cache_buffers.gated_delta_net;
                layer.run(args.io, .{
                    .inputs = .{
                        .hidden = hidden_buffer,
                        .active_length = args.active_length_buf.*,
                        .cache = .{ .conv_state = cache.conv_state, .recurrent_state = cache.recurrent_state, .layer_index = layer_index_buffer },
                    },
                    .outputs = .{ .hidden = &hidden_buffer, .conv_state = &cache.conv_state, .recurrent_state = &cache.recurrent_state },
                }, .{});
            },
        }
    }

    runner.sample.run(args.io, .{
        .inputs = .{
            .hidden = hidden_buffer,
            .tokens = args.tokens_buf.*,
            .active_length = args.active_length_buf.*,
            .rng = args.rng_buffers.*,
            .token_index = args.token_index_buf.*,
        },
        .outputs = .{
            .tokens = args.next_token_buf,
            .rng = args.rng_buffers,
            .token_index = args.token_index_buf,
        },
    }, .{});
}

pub const VerifyArgs = struct {
    io: std.Io,
    /// The last sampled token, then the drafted ones.
    tokens_buf: *const zml.Buffer,
    /// Position of the first of `tokens_buf`.
    token_index_buf: *const zml.Buffer,
    /// Receives the model's sample after each of `tokens_buf`.
    sampled_tokens_out: *zml.Buffer,
    /// Receives the hidden states the samples come from.
    hidden_out: *zml.Buffer,
    kv_cache_buffers: *zml.Bufferized(model.KvCache),
    steps_buffers: *zml.Bufferized(model.KvCache.GatedDeltaNetSteps),
    rng_buffers: *zml.Bufferized(zml.Tensor.Rng),
};

/// Runs the model over the tokens of `args.tokens_buf`. The self attention caches take them
/// all, while the linear attention states after each token go to `args.steps_buffers`, for
/// `SpeculativeExe.select` to keep the last accepted one.
pub fn runVerify(runner: *VerifyRunner, args: VerifyArgs, layer_index_buffers: []const zml.Buffer) void {
    var hidden_buffer: zml.Buffer = undefined;
    runner.embed.run(args.io, .{
        .inputs = .{ .tokens = args.tokens_buf.* },
        .outputs = .{ .hidden = &hidden_buffer },
    }, .{});

    for (runner.layers, layer_index_buffers) |*layer_runner, layer_index_buffer| {
        switch (layer_runner.*) {
            .full_attention => |*layer| {
                const cache = &args.kv_cache_buffers.self_attn;
                layer.run(args.io, .{
                    .inputs = .{
                        .hidden = hidden_buffer,
                        .token_index = args.token_index_buf.*,
                        .cache = .{ .k = cache.k, .v = cache.v, .layer_index = layer_index_buffer },
                    },
                    .outputs = .{ .hidden = &hidden_buffer, .k = &cache.k, .v = &cache.v },
                }, .{});
            },
            .linear_attention => |*layer| {
                const cache = &args.kv_cache_buffers.gated_delta_net;
                const steps = args.steps_buffers;
                layer.run(args.io, .{
                    .inputs = .{
                        .hidden = hidden_buffer,
                        .cache = .{ .conv_state = cache.conv_state, .recurrent_state = cache.recurrent_state, .layer_index = layer_index_buffer },
                        .steps = steps.*,
                    },
                    .outputs = .{ .hidden = &hidden_buffer, .conv_state = &steps.conv_state, .recurrent_state = &steps.recurrent_state },
                }, .{});
            },
        }
    }

    runner.sample.run(args.io, .{
        .inputs = .{ .hidden = hidden_buffer, .rng = args.rng_buffers.* },
        .outputs = .{ .tokens = args.sampled_tokens_out, .rng = args.rng_buffers },
    }, .{});
    args.hidden_out.* = hidden_buffer;
}

fn compileKernel(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    qwen_model: model.Model,
    parameters: CompilationOptions,
    seqlen: usize,
    phase: Phase,
    progress: *std.Progress.Node,
) !KernelExe {
    const full_index = findFirstLayerIndex(qwen_model.config.text_config.layer_types, .full_attention) orelse return error.MissingFullAttentionLayer;
    const linear_index = findFirstLayerIndex(qwen_model.config.text_config.layer_types, .linear_attention) orelse return error.MissingLinearAttentionLayer;

    const embed = try compileEmbed(allocator, io, platform, qwen_model, parameters, seqlen, phase, progress);
    errdefer embed.deinit();
    const full_attention = try compileFullAttention(allocator, io, platform, qwen_model, parameters, seqlen, full_index, phase, progress);
    errdefer full_attention.deinit();
    const linear_attention = try compileLinearAttention(allocator, io, platform, qwen_model, parameters, seqlen, linear_index, phase, progress);
    errdefer linear_attention.deinit();
    const sample = try compileSample(allocator, io, platform, qwen_model, parameters, seqlen, phase, progress);
    errdefer sample.deinit();
    return .{ .embed = embed, .full_attention = full_attention, .linear_attention = linear_attention, .sample = sample };
}

fn compileEmbed(allocator: std.mem.Allocator, io: std.Io, platform: *const zml.Platform, mdl: model.Model, parameters: CompilationOptions, seqlen: usize, phase: Phase, progress: *std.Progress.Node) !zml.FnExe(model.EmbedTokens.forward) {
    progress.increaseEstimatedTotalItems(1);
    var node = progress.start(phase.startMessage("embed tokens"), 1);
    defer node.end();
    const from: std.Io.Timestamp = .now(io, .awake);
    defer phase.logCompileDone(log, "embed tokens", io, from);
    return zml.FnExe(model.EmbedTokens.forward).compile(allocator, io, platform, .{ .meshes = &parameters.meshes.all(), .program_name = phase.programName("qwen3_5", "embed_tokens") }, .{.{
        .embedding = .{ .embed_tokens = mdl.text_model.embed_tokens },
        .tokens = zml.Tensor.init(.{ .b = 1, .s = seqlen }, .u32),
    }});
}

fn compileFullAttention(allocator: std.mem.Allocator, io: std.Io, platform: *const zml.Platform, mdl: model.Model, parameters: CompilationOptions, seqlen: usize, layer_index: usize, phase: Phase, progress: *std.Progress.Node) !zml.FnExe(model.TransformerLayer.forwardSelfAttn) {
    progress.increaseEstimatedTotalItems(1);
    var node = progress.start(phase.startMessage("full attention layer"), 1);
    defer node.end();
    const from: std.Io.Timestamp = .now(io, .awake);
    defer phase.logCompileDone(log, "full attention layer", io, from);
    return zml.FnExe(model.TransformerLayer.forwardSelfAttn).compile(allocator, io, platform, .{ .meshes = &parameters.meshes.all(), .program_name = phase.programName("qwen3_5", "full_attention_layer") }, .{.{
        .layer = mdl.text_model.layers[layer_index],
        .hidden = hiddenTensor(mdl, seqlen, parameters.meshes.model),
        .token_index = parameters.token_index,
        .cache = .{
            .k = parameters.kv_cache.self_attn.k,
            .v = parameters.kv_cache.self_attn.v,
            .layer_index = zml.Tensor.init(.{}, .u32),
        },
    }});
}

fn compileLinearAttention(allocator: std.mem.Allocator, io: std.Io, platform: *const zml.Platform, mdl: model.Model, parameters: CompilationOptions, seqlen: usize, layer_index: usize, phase: Phase, progress: *std.Progress.Node) !zml.FnExe(model.TransformerLayer.forwardLinearAttn) {
    progress.increaseEstimatedTotalItems(1);
    var node = progress.start(phase.startMessage("linear attention layer"), 1);
    defer node.end();
    const from: std.Io.Timestamp = .now(io, .awake);
    defer phase.logCompileDone(log, "linear attention layer", io, from);
    return zml.FnExe(model.TransformerLayer.forwardLinearAttn).compile(allocator, io, platform, .{ .meshes = &parameters.meshes.all(), .program_name = phase.programName("qwen3_5", "linear_attention_layer") }, .{.{
        .layer = mdl.text_model.layers[layer_index],
        .hidden = hiddenTensor(mdl, seqlen, parameters.meshes.model),
        .active_length = zml.Tensor.init(.{}, .u32),
        .cache = .{
            .conv_state = parameters.kv_cache.gated_delta_net.conv_state,
            .recurrent_state = parameters.kv_cache.gated_delta_net.recurrent_state,
            .layer_index = zml.Tensor.init(.{}, .u32),
        },
    }});
}

fn compileSample(allocator: std.mem.Allocator, io: std.Io, platform: *const zml.Platform, mdl: model.Model, parameters: CompilationOptions, seqlen: usize, phase: Phase, progress: *std.Progress.Node) !zml.FnExe(model.Sampler.sampleTokens) {
    progress.increaseEstimatedTotalItems(1);
    var node = progress.start(phase.startMessage("sampler"), 1);
    defer node.end();
    const from: std.Io.Timestamp = .now(io, .awake);
    defer phase.logCompileDone(log, "sampler", io, from);
    return zml.FnExe(model.Sampler.sampleTokens).compile(allocator, io, platform, .{ .meshes = &parameters.meshes.all(), .program_name = phase.programName("qwen3_5", "sampler") }, .{.{
        .sampler = mdl.sampler(),
        .hidden = hiddenTensor(mdl, seqlen, parameters.meshes.model),
        .tokens = .init(.{ .b = 1, .s = seqlen }, .u32),
        .active_length = .init(.{}, .u32),
        .rng = parameters.rng,
        .token_index = parameters.token_index,
    }});
}

fn compileVerify(allocator: std.mem.Allocator, io: std.Io, platform: *const zml.Platform, mdl: model.Model, parameters: CompilationOptions, seqlen: usize, progress: *std.Progress.Node) !VerifyExe {
    const phase: Phase = .verify;
    const full_index = findFirstLayerIndex(mdl.config.text_config.layer_types, .full_attention) orelse return error.MissingFullAttentionLayer;
    const linear_index = findFirstLayerIndex(mdl.config.text_config.layer_types, .linear_attention) orelse return error.MissingLinearAttentionLayer;

    const embed = try compileEmbed(allocator, io, platform, mdl, parameters, seqlen, phase, progress);
    errdefer embed.deinit();
    const full_attention = try compileFullAttention(allocator, io, platform, mdl, parameters, seqlen, full_index, phase, progress);
    errdefer full_attention.deinit();

    const linear_attention = b: {
        progress.increaseEstimatedTotalItems(1);
        var node = progress.start(phase.startMessage("linear attention layer"), 1);
        defer node.end();
        const from: std.Io.Timestamp = .now(io, .awake);
        defer phase.logCompileDone(log, "linear attention layer", io, from);
        break :b try VerifyExe.LinearAttention.compile(allocator, io, platform, .{ .meshes = &parameters.meshes.all(), .program_name = phase.programName("qwen3_5", "linear_attention_layer") }, .{.{
            .layer = mdl.text_model.layers[linear_index],
            .hidden = hiddenTensor(mdl, seqlen, parameters.meshes.model),
            .cache = .{
                .conv_state = parameters.kv_cache.gated_delta_net.conv_state,
                .recurrent_state = parameters.kv_cache.gated_delta_net.recurrent_state,
                .layer_index = zml.Tensor.init(.{}, .u32),
            },
            .steps = parameters.verify_steps,
        }});
    };
    errdefer linear_attention.deinit();

    const sample = b: {
        progress.increaseEstimatedTotalItems(1);
        var node = progress.start(phase.startMessage("sampler"), 1);
        defer node.end();
        const from: std.Io.Timestamp = .now(io, .awake);
        defer phase.logCompileDone(log, "sampler", io, from);
        break :b try VerifyExe.Sample.compile(allocator, io, platform, .{ .meshes = &parameters.meshes.all(), .program_name = phase.programName("qwen3_5", "sampler") }, .{.{
            .sampler = mdl.sampler(),
            .hidden = hiddenTensor(mdl, seqlen, parameters.meshes.model),
            .rng = parameters.rng,
        }});
    };
    return .{ .embed = embed, .full_attention = full_attention, .linear_attention = linear_attention, .sample = sample };
}

fn compileSelect(allocator: std.mem.Allocator, io: std.Io, platform: *const zml.Platform, parameters: CompilationOptions, progress: *std.Progress.Node) !zml.FnExe(model.KvCache.GatedDeltaNetSteps.select) {
    const phase: Phase = .verify;
    progress.increaseEstimatedTotalItems(1);
    var node = progress.start(phase.startMessage("state selection"), 1);
    defer node.end();
    const from: std.Io.Timestamp = .now(io, .awake);
    defer phase.logCompileDone(log, "state selection", io, from);
    return zml.FnExe(model.KvCache.GatedDeltaNetSteps.select).compile(allocator, io, platform, .{ .meshes = &parameters.meshes.all(), .program_name = phase.programName("qwen3_5", "select_states") }, .{.{
        .steps = parameters.verify_steps,
        .conv_state = parameters.kv_cache.gated_delta_net.conv_state,
        .recurrent_state = parameters.kv_cache.gated_delta_net.recurrent_state,
        .step = zml.Tensor.init(.{}, .u32),
    }});
}

fn compileDraft(allocator: std.mem.Allocator, io: std.Io, platform: *const zml.Platform, mdl: model.Model, parameters: CompilationOptions, seqlen: usize, phase: Phase, progress: *std.Progress.Node) !zml.FnExe(model.Mtp.draft) {
    const mtp = mdl.mtp orelse return error.MissingMtpLayer;
    progress.increaseEstimatedTotalItems(1);
    var node = progress.start(phase.startMessage("draft head"), 1);
    defer node.end();
    const from: std.Io.Timestamp = .now(io, .awake);
    defer phase.logCompileDone(log, "draft head", io, from);
    return zml.FnExe(model.Mtp.draft).compile(allocator, io, platform, .{ .meshes = &parameters.meshes.all(), .program_name = phase.programName("qwen3_5", "draft_head") }, .{.{
        .block = mtp.block,
        // The final norm and `mtp.norm` have the same shape, so one executable takes either.
        .hidden_norm = mdl.text_model.norm,
        .sampler = .{ .norm = mtp.norm, .lm_head = mdl.lm_head, .gen_options = mdl.gen_options },
        .hidden = hiddenTensor(mdl, seqlen, parameters.meshes.model),
        .embedded = hiddenTensor(mdl, seqlen, parameters.meshes.model),
        .token_index = parameters.token_index,
        .active_length = .init(.{}, .u32),
        .cache = parameters.draft_cache,
        .rng = parameters.rng,
    }});
}

fn hiddenTensor(mdl: model.Model, seqlen: usize, mesh: *const zml.Mesh) zml.Tensor {
    return .fromShape(zml.Shape.init(
        .{ .b = 1, .s = seqlen, .d = mdl.config.text_config.hidden_size },
        mdl.text_model.embed_tokens.weight.dtype(),
    ).withPartitioning(mesh, .{ .b = .replicated, .s = .replicated, .d = .replicated }));
}

fn findFirstLayerIndex(layer_types: []const model.LayerType, target: model.LayerType) ?usize {
    for (layer_types, 0..) |layer_type, index| if (layer_type == target) return index;
    return null;
}
