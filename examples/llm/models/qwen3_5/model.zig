const std = @import("std");

const zml = @import("zml");
const stdx = zml.stdx;

const common = @import("../common.zig");
const inference = @import("inference.zig");

const log = std.log.scoped(.qwen3_5);

pub const Config = struct {
    text_config: TextConfig,
};

pub const TextConfig = struct {
    // General
    num_hidden_layers: i64,
    layer_types: []const LayerType,
    hidden_size: i64,
    max_position_embeddings: i64,
    rms_norm_eps: f32,
    // Self attention
    head_dim: i64,
    num_attention_heads: i64,
    num_key_value_heads: i64,
    rope_parameters: RopeParameters,
    // Linear attention
    linear_conv_kernel_dim: i64,
    linear_key_head_dim: i64,
    linear_num_key_heads: i64,
    linear_num_value_heads: i64,
    linear_value_head_dim: i64,
    // Multi-token prediction
    mtp_num_hidden_layers: i64 = 0,
};

// Each layer uses either: full attention (SelfAttn) or linear attention (GatedDeltaNet).
pub const LayerType = enum {
    linear_attention,
    full_attention,
};

pub const RopeParameters = struct {
    mrope_section: [3]i64,
    partial_rotary_factor: f32,
    rope_theta: f32,
};

pub const LoadedModel = struct {
    inner: Model,
    parsed_config: std.json.Parsed(Config),

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        repo: std.Io.Dir,
        store: zml.io.TensorStore.View,
        generation: common.GenerationOptions,
    ) !LoadedModel {
        const parsed_config = try common.parseConfig(Config, allocator, io, repo);
        errdefer parsed_config.deinit();

        const options: Model.GenOptions = .{
            .sampling_strategy = generation.sampling_strategy,
            .max_seq_len = parsed_config.value.text_config.max_position_embeddings,
            .draft_tokens = generation.draft_tokens,
        };

        return .{
            .inner = try .init(allocator, store, parsed_config.value, options),
            .parsed_config = parsed_config,
        };
    }

    pub fn deinit(self: *LoadedModel, allocator: std.mem.Allocator) void {
        self.inner.deinit(allocator);
        self.parsed_config.deinit();
    }

    pub fn loadBuffers(
        self: *const LoadedModel,
        allocator: std.mem.Allocator,
        io: std.Io,
        platform: *const zml.Platform,
        store: *zml.io.TensorStore,
        progress: *std.Progress.Node,
    ) !Buffers {
        progress.increaseEstimatedTotalItems(store.view().count());
        const now: std.Io.Timestamp = .now(io, .awake);

        var buffers = try zml.mem.bufferize(allocator, Model, &self.inner);
        errdefer self.unloadBuffers(&buffers, allocator);

        var loader: zml.io.Loader = try .init(allocator, platform, .{
            .dma_chunks = 32,
            .dma_chunk_size = 256 * zml.MiB,
            .parallelism = 16,
        });
        defer loader.deinit();

        try loader.load(io, Model, &self.inner, &buffers, store, .{ .progress = progress });
        try loader.await(io);

        const took = now.untilNow(io, .awake);
        const total_bytes: u64 = loader.bytes_loaded.raw;
        const bytes_per_sec: u64 = @intFromFloat(@as(f64, @floatFromInt(total_bytes)) / (@as(f64, @floatFromInt(took.nanoseconds)) / std.time.ns_per_s));
        log.info("Loaded weights [{Bi:.2}, {f}, {Bi:.2}/s]", .{ total_bytes, took, bytes_per_sec });

        return buffers;
    }

    pub fn unloadBuffers(self: *const LoadedModel, buffers: *Buffers, allocator: std.mem.Allocator) void {
        _ = self;
        Model.unloadBuffers(buffers, allocator);
    }

    pub fn compile(
        self: *const LoadedModel,
        allocator: std.mem.Allocator,
        io: std.Io,
        platform: *const zml.Platform,
        backend: zml.attention.Backend,
        meshes: common.Meshes,
        seqlen: usize,
        progress: *std.Progress.Node,
    ) !inference.CompiledModel {
        _ = backend;
        const params = inference.CompilationParameters.init(self.inner, self.parsed_config.value, @intCast(seqlen), meshes);
        return inference.CompiledModel.init(allocator, io, platform, self, self.inner, params, progress);
    }
};

pub const Buffers = zml.Bufferized(Model);

pub const Model = struct {
    pub const GenOptions = struct {
        sampling_strategy: zml.nn.SamplingStrategy = .{},
        max_seq_len: i64,
        /// Tokens drafted per decoding step by the multi-token prediction head, 0 to decode
        /// without speculation.
        draft_tokens: u32 = 0,
    };

    pub const SpecialTokens = struct {
        im_start_token_id: u32,
        im_end_token_id: u32,
        end_of_text_token_id: u32,
    };

    text_model: TextModel,
    lm_head: zml.nn.Linear,
    /// Loaded only to draft tokens, see `GenOptions.draft_tokens`.
    mtp: ?Mtp,

    config: Config,
    gen_options: GenOptions,
    special_tokens: SpecialTokens = .{
        .im_start_token_id = 248045,
        .im_end_token_id = 248046,
        .end_of_text_token_id = 248044,
    },

    pub fn init(allocator: std.mem.Allocator, store: zml.io.TensorStore.View, config: Config, gen_options: GenOptions) !Model {
        // For some Qwen3.5 versions, the output projection lm_head has a standalone weight tensor, while for others it's the same as the input embedding layer
        const lm_head_prefix = b: {
            if (store.hasKey("lm_head.weight")) break :b "lm_head";
            break :b "model.language_model.embed_tokens";
        };
        const mtp: ?Mtp = b: {
            if (gen_options.draft_tokens == 0) break :b null;
            if (config.text_config.mtp_num_hidden_layers != 1 or !store.hasKey("mtp.fc.weight")) {
                log.err("Drafting tokens needs one multi-token prediction layer, the checkpoint has {d}", .{config.text_config.mtp_num_hidden_layers});
                return error.MissingMtpLayer;
            }
            break :b try .init(store.withPrefix("mtp"), config);
        };
        return .{
            .text_model = try .init(allocator, store.withPrefix("model.language_model"), config),
            .lm_head = .init(
                store.withPrefix(lm_head_prefix).createTensor("weight", .{ .dout, .d }, .model, .{ .dout = .model, .d = .replicated }),
                null,
                .d,
            ),
            .mtp = mtp,
            .config = config,
            .gen_options = gen_options,
        };
    }

    pub fn deinit(self: Model, allocator: std.mem.Allocator) void {
        self.text_model.deinit(allocator);
    }

    pub fn load(
        self: *const Model,
        allocator: std.mem.Allocator,
        io: std.Io,
        platform: *const zml.Platform,
        store: *zml.io.TensorStore,
        meshes: []const *const zml.Mesh,
        progress: *std.Progress.Node,
    ) !zml.Bufferized(Model) {
        progress.increaseEstimatedTotalItems(store.view().count());
        const now: std.Io.Timestamp = .now(io, .awake);

        var buffers = try zml.mem.bufferize(allocator, Model, self);
        errdefer Model.unloadBuffers(&buffers, allocator);

        var loader: zml.io.Loader = try .init(allocator, platform, .{
            .dma_chunks = 32,
            .dma_chunk_size = 256 * zml.MiB,
            .parallelism = 16,
        });
        defer loader.deinit();

        loader.load(io, Model, self, &buffers, store, meshes);
        try loader.await(io);

        const took = now.untilNow(io, .awake);
        const total_bytes: u64 = loader.bytes_loaded.raw;
        const bytes_per_sec: u64 = @intFromFloat(@as(f64, @floatFromInt(total_bytes)) / (@as(f64, @floatFromInt(took.nanoseconds)) / std.time.ns_per_s));
        log.info("Loaded weights [{Bi:.2}, {f}, {Bi:.2}/s]", .{ total_bytes, took, bytes_per_sec });

        return buffers;
    }

    pub fn unloadBuffers(self: *zml.Bufferized(Model), allocator: std.mem.Allocator) void {
        TextModel.unloadBuffers(&self.text_model, allocator);
        zml.nn.Linear.unloadBuffers(&self.lm_head);
        if (self.mtp) |*mtp| Mtp.unloadBuffers(mtp);
    }
    pub fn forward(
        self: Model,
        tokens_: zml.Tensor,
        token_index: zml.Tensor,
        active_length: zml.Tensor,
        kv_cache: KvCache,
        rng: zml.Tensor.Rng,
    ) struct { zml.Tensor, KvCache, zml.Tensor.Rng } {
        const tokens = tokens_.withPartialTags(.{.s});
        const text_model_output, const updated_kv_cache = self.text_model.forward(tokens, token_index, active_length, kv_cache);
        const result = Sampler.sampleTokens(.{
            .sampler = self.sampler(),
            .hidden = text_model_output,
            .tokens = tokens,
            .active_length = active_length,
            .rng = rng,
            .token_index = token_index,
        });
        return .{ result.tokens, updated_kv_cache, result.rng };
    }

    pub fn sampler(self: Model) Sampler {
        return .{
            .norm = self.text_model.norm,
            .lm_head = self.lm_head,
            .gen_options = self.gen_options,
        };
    }
};

pub const Sampler = struct {
    norm: RmsNorm,
    lm_head: zml.nn.Linear,
    gen_options: Model.GenOptions,

    pub const Input = struct {
        sampler: Sampler,
        hidden: zml.Tensor,
        tokens: zml.Tensor,
        active_length: zml.Tensor,
        rng: zml.Tensor.Rng,
        token_index: zml.Tensor,
    };

    pub const Output = struct {
        tokens: zml.Tensor,
        rng: zml.Tensor.Rng,
        token_index: zml.Tensor,
    };

    pub fn sampleTokens(input: Input) Output {
        const self = input.sampler;
        const last_index = input.active_length.convert(.i32).addConstant(-1);
        const x = self.norm.forward(input.hidden.slice(.s, .dyn(last_index, 1)));
        const logits = self.lm_head.forward(x.withPartialTags(.{.d}), x.dtype()).rename(.{ .dout = .voc });
        const next_tokens, const new_rng = zml.nn.sampleTokens(logits, self.gen_options.sampling_strategy, input.rng);
        const tokens = next_tokens.convert(.u32);
        return .{
            .tokens = if (input.tokens.dim(.s) == 1) tokens.reuseBuffer(input.tokens) else tokens,
            .rng = new_rng,
            .token_index = input.token_index.addConstant(1).reuseBuffer(input.token_index),
        };
    }

    pub const EveryTokenInput = struct {
        sampler: Sampler,
        hidden: zml.Tensor,
        rng: zml.Tensor.Rng,
    };

    pub const EveryTokenOutput = struct {
        tokens: zml.Tensor,
        rng: zml.Tensor.Rng,
    };

    /// Samples a next token at every position of `hidden`, as speculative decoding does to
    /// check each draft token against the model.
    pub fn sampleEveryToken(input: EveryTokenInput) EveryTokenOutput {
        const self = input.sampler;
        const x = self.norm.forward(input.hidden);
        const logits = self.lm_head.forward(x.withPartialTags(.{.d}), x.dtype()).rename(.{ .dout = .voc });
        const next_tokens, const new_rng = zml.nn.sampleTokens(logits, self.gen_options.sampling_strategy, input.rng);
        return .{ .tokens = next_tokens.convert(.u32), .rng = new_rng };
    }
};

pub const EmbedTokens = struct {
    embed_tokens: zml.nn.TokenEmbedding,

    pub const Input = struct {
        embedding: EmbedTokens,
        tokens: zml.Tensor,
    };

    pub const Output = struct {
        hidden: zml.Tensor,
    };

    pub fn forward(input: Input) Output {
        const tokens = input.tokens.withPartialTags(.{.s});
        return .{ .hidden = input.embedding.embed_tokens.forward(tokens)
            .withPartialTags(.{.d})
            .replicate() };
    }
};

pub const TextModel = struct {
    embed_tokens: zml.nn.TokenEmbedding,
    layers: []TransformerLayer,
    norm: RmsNorm,

    pub fn init(
        allocator: std.mem.Allocator,
        store: zml.io.TensorStore.View,
        config: Config,
    ) !TextModel {
        const layers = try allocator.alloc(TransformerLayer, @intCast(config.text_config.num_hidden_layers));
        errdefer allocator.free(layers);

        for (layers, 0..) |*layer, i| {
            layer.* = try .init(store.withPrefix("layers").withLayer(i), config, i);
        }

        return .{
            .embed_tokens = .{ .weight = store.createTensor("embed_tokens.weight", .{ .voc, .d }, .model, .{ .voc = .replicated, .d = .model }) },
            .layers = layers,
            .norm = RmsNorm.init(store.withPrefix("norm"), config.text_config.rms_norm_eps),
        };
    }

    pub fn deinit(self: TextModel, allocator: std.mem.Allocator) void {
        allocator.free(self.layers);
    }

    pub fn unloadBuffers(self: *zml.Bufferized(TextModel), allocator: std.mem.Allocator) void {
        self.embed_tokens.weight.deinit();
        for (self.layers) |*layer| {
            TransformerLayer.unloadBuffers(layer);
        }
        allocator.free(self.layers);
        RmsNorm.unloadBuffers(&self.norm);
    }

    pub fn forward(
        self: TextModel,
        tokens: zml.Tensor,
        token_index: zml.Tensor,
        active_length: zml.Tensor,
        kv_cache: KvCache,
    ) struct { zml.Tensor, KvCache } {
        var hidden_states = EmbedTokens.forward(.{
            .embedding = .{ .embed_tokens = self.embed_tokens },
            .tokens = tokens,
        }).hidden;

        var updated_kv_cache = kv_cache;
        for (self.layers, 0..) |layer, i| {
            hidden_states, updated_kv_cache = layer.forward(hidden_states, token_index, active_length, updated_kv_cache.atLayer(i));
        }

        return .{ hidden_states, updated_kv_cache.reuseBuffer(kv_cache) };
    }
};

pub const TransformerLayer = struct {
    const Attn = union(LayerType) {
        linear_attention: GatedDeltaNet,
        full_attention: SelfAttn,
    };

    input_layernorm: RmsNorm,
    attn: Attn,
    mlp: Mlp,
    post_attention_layernorm: RmsNorm,

    pub const SelfAttnInput = struct {
        layer: TransformerLayer,
        hidden: zml.Tensor,
        token_index: zml.Tensor,
        cache: KvCache.SelfAttnCache,
    };

    /// The layer returns only the cache tensors it updates. Returning the layer index too would
    /// make XLA copy that input into a new buffer at every call.
    pub const SelfAttnOutput = struct {
        hidden: zml.Tensor,
        k: zml.Tensor,
        v: zml.Tensor,
    };

    pub const LinearAttnInput = struct {
        layer: TransformerLayer,
        hidden: zml.Tensor,
        active_length: zml.Tensor,
        cache: KvCache.GatedDeltaNetCache,
    };

    /// See `SelfAttnOutput`.
    pub const LinearAttnOutput = struct {
        hidden: zml.Tensor,
        conv_state: zml.Tensor,
        recurrent_state: zml.Tensor,
    };

    pub const LinearAttnStepsInput = struct {
        layer: TransformerLayer,
        hidden: zml.Tensor,
        cache: KvCache.GatedDeltaNetCache,
        steps: KvCache.GatedDeltaNetSteps,
    };

    /// The cache is left as it was: the states after each position go to `steps` instead.
    pub const LinearAttnStepsOutput = struct {
        hidden: zml.Tensor,
        conv_state: zml.Tensor,
        recurrent_state: zml.Tensor,
    };

    pub fn init(store: zml.io.TensorStore.View, config: Config, layer_index: usize) !TransformerLayer {
        return initType(store, config, config.text_config.layer_types[layer_index]);
    }

    pub fn initType(store: zml.io.TensorStore.View, config: Config, layer_type: LayerType) !TransformerLayer {
        const attn: Attn = switch (layer_type) {
            .full_attention => .{ .full_attention = try .init(store.withPrefix("self_attn"), config) },
            .linear_attention => .{ .linear_attention = .init(store.withPrefix("linear_attn"), config) },
        };
        return .{
            .input_layernorm = RmsNorm.init(store.withPrefix("input_layernorm"), config.text_config.rms_norm_eps),
            .attn = attn,
            .mlp = .init(store.withPrefix("mlp")),
            .post_attention_layernorm = RmsNorm.init(store.withPrefix("post_attention_layernorm"), config.text_config.rms_norm_eps),
        };
    }

    pub fn unloadBuffers(self: *zml.Bufferized(TransformerLayer)) void {
        RmsNorm.unloadBuffers(&self.input_layernorm);
        switch (self.attn) {
            .full_attention => |*self_attn| SelfAttn.unloadBuffers(self_attn),
            .linear_attention => |*linear_attn| GatedDeltaNet.unloadBuffers(linear_attn),
        }
        Mlp.unloadBuffers(&self.mlp);
        RmsNorm.unloadBuffers(&self.post_attention_layernorm);
    }

    pub fn forward(
        self: TransformerLayer,
        x0: zml.Tensor,
        token_index: zml.Tensor,
        active_length: zml.Tensor,
        kv_cache: KvCache.LayerView,
    ) struct { zml.Tensor, KvCache } {
        const x0_replicated = x0.withPartitioning(.model, .{ .d = .replicated });
        const normalized_x0 = self.input_layernorm.forward(x0_replicated);

        var attention_output: zml.Tensor = undefined;
        var updated_kv_cache: KvCache = kv_cache.parent;
        switch (self.attn) {
            .full_attention => |*self_attn| {
                const cache = switch (kv_cache.cache) {
                    .self_attn => |cache| cache,
                    .linear_attn => unreachable,
                };
                const result = self_attn.forward(normalized_x0, token_index, cache);
                attention_output = result[0];
                updated_kv_cache.self_attn = result[1].reuseBuffer(updated_kv_cache.self_attn);
            },
            .linear_attention => |*linear_attn| {
                const cache = switch (kv_cache.cache) {
                    .linear_attn => |cache| cache,
                    .self_attn => unreachable,
                };
                const result = linear_attn.forward(normalized_x0, cache, active_length);
                attention_output = result[0];
                updated_kv_cache.gated_delta_net = result[1].reuseBuffer(updated_kv_cache.gated_delta_net);
            },
        }

        const x1 = attention_output.add(x0_replicated).withPartitioning(.model, .{ .d = .replicated });
        const normalized_hidden = self.post_attention_layernorm.forward(x1);

        const mlp_output = self.mlp.forward(normalized_hidden).withPartitioning(.model, .{ .d = .replicated });

        return .{ mlp_output.add(x1).withPartitioning(.model, .{ .d = .replicated }).reuseBuffer(x0), updated_kv_cache };
    }

    pub fn forwardSelfAttn(input: SelfAttnInput) SelfAttnOutput {
        const self = input.layer;
        const x0 = input.hidden;
        const x0_replicated = x0.withPartitioning(.model, .{ .d = .replicated });
        const normalized_x0 = self.input_layernorm.forward(x0_replicated);

        const self_attn = switch (self.attn) {
            .full_attention => |self_attn| self_attn,
            .linear_attention => unreachable,
        };
        const attention_output, const updated_cache = self_attn.forward(normalized_x0, input.token_index, input.cache);

        const x1 = attention_output.add(x0_replicated).withPartitioning(.model, .{ .d = .replicated });
        const normalized_hidden = self.post_attention_layernorm.forward(x1);
        const mlp_output = self.mlp.forward(normalized_hidden).withPartitioning(.model, .{ .d = .replicated });

        return .{
            .hidden = mlp_output.add(x1).withPartitioning(.model, .{ .d = .replicated }).reuseBuffer(x0),
            .k = updated_cache.k,
            .v = updated_cache.v,
        };
    }

    pub fn forwardLinearAttn(input: LinearAttnInput) LinearAttnOutput {
        const self = input.layer;
        const x0 = input.hidden;
        const x0_replicated = x0.withPartitioning(.model, .{ .d = .replicated });
        const normalized_x0 = self.input_layernorm.forward(x0_replicated);

        const linear_attn = switch (self.attn) {
            .linear_attention => |linear_attn| linear_attn,
            .full_attention => unreachable,
        };
        const attention_output, const updated_cache = linear_attn.forward(normalized_x0, input.cache, input.active_length);

        const x1 = attention_output.add(x0_replicated).withPartitioning(.model, .{ .d = .replicated });
        const normalized_hidden = self.post_attention_layernorm.forward(x1);
        const mlp_output = self.mlp.forward(normalized_hidden).withPartitioning(.model, .{ .d = .replicated });

        return .{
            .hidden = mlp_output.add(x1).withPartitioning(.model, .{ .d = .replicated }).reuseBuffer(x0),
            .conv_state = updated_cache.conv_state,
            .recurrent_state = updated_cache.recurrent_state,
        };
    }

    /// `forwardLinearAttn` over tokens that follow the cached ones, keeping the state after each.
    pub fn forwardLinearAttnSteps(input: LinearAttnStepsInput) LinearAttnStepsOutput {
        const self = input.layer;
        const x0 = input.hidden;
        const x0_replicated = x0.withPartitioning(.model, .{ .d = .replicated });
        const normalized_x0 = self.input_layernorm.forward(x0_replicated);

        const linear_attn = switch (self.attn) {
            .linear_attention => |linear_attn| linear_attn,
            .full_attention => unreachable,
        };
        const attention_output, const conv_states, const recurrent_states = linear_attn.forwardSteps(normalized_x0, input.cache);
        const updated_steps = input.steps.update(input.cache.layer_index, conv_states, recurrent_states);

        const x1 = attention_output.add(x0_replicated).withPartitioning(.model, .{ .d = .replicated });
        const normalized_hidden = self.post_attention_layernorm.forward(x1);
        const mlp_output = self.mlp.forward(normalized_hidden).withPartitioning(.model, .{ .d = .replicated });

        return .{
            .hidden = mlp_output.add(x1).withPartitioning(.model, .{ .d = .replicated }).reuseBuffer(x0),
            .conv_state = updated_steps.conv_state,
            .recurrent_state = updated_steps.recurrent_state,
        };
    }
};

pub const Mlp = struct {
    up_proj: zml.nn.Linear,
    gate_proj: zml.nn.Linear,
    down_proj: zml.nn.Linear,

    pub fn init(store: zml.io.TensorStore.View) Mlp {
        return .{
            .up_proj = .fromStore(store.withPrefix("up_proj"), .{ .dout, .d }, .d, .model, .{ .dout = .model, .d = .replicated }, .{ .dout = .model }),
            .gate_proj = .fromStore(store.withPrefix("gate_proj"), .{ .dout, .d }, .d, .model, .{ .dout = .model, .d = .replicated }, .{ .dout = .model }),
            .down_proj = .fromStore(store.withPrefix("down_proj"), .{ .d, .dout }, .dout, .model, .{ .d = .replicated, .dout = .model }, .{ .d = .replicated }),
        };
    }

    pub fn unloadBuffers(self: *zml.Bufferized(Mlp)) void {
        zml.Buffer.deinitAll(Mlp, self);
    }

    pub fn forward(self: Mlp, x: zml.Tensor) zml.Tensor {
        const up_projed = self.up_proj.forward(x, x.dtype());
        const gate = self.gate_proj.forward(x, x.dtype());
        const hidden = gate.silu().mul(up_projed);

        const output = self.down_proj.forward(hidden, hidden.dtype());
        return output;
    }
};

pub const SelfAttn = struct {
    q_proj: zml.nn.Linear,
    k_proj: zml.nn.Linear,
    v_proj: zml.nn.Linear,

    q_norm: RmsNorm,
    k_norm: RmsNorm,

    num_heads: i64,
    num_kv_heads: i64,
    head_dim: i64,
    rotary_dim: i64,
    rotary_embed: TextRotaryEmbedding,
    o_proj: zml.nn.Linear,

    fn initProj(store: zml.io.TensorStore.View, partitions: anytype, bias_partitions: anytype) zml.nn.Linear {
        return .fromStore(store, .{ .dout, .d }, .d, .model, partitions, bias_partitions);
    }

    pub fn init(store: zml.io.TensorStore.View, config: Config) !SelfAttn {
        const rotary_dim: i64 = @intFromFloat(@as(f32, @floatFromInt(config.text_config.head_dim)) *
            config.text_config.rope_parameters.partial_rotary_factor);
        return .{
            .q_proj = initProj(store.withPrefix("q_proj"), .{ .dout = .model, .d = .replicated }, .{ .dout = .model }),
            .k_proj = initProj(store.withPrefix("k_proj"), .{ .dout = .model, .d = .replicated }, .{ .dout = .model }),
            .v_proj = initProj(store.withPrefix("v_proj"), .{ .dout = .model, .d = .replicated }, .{ .dout = .model }),
            .o_proj = initProj(store.withPrefix("o_proj"), .{ .dout = .replicated, .d = .model }, .{ .dout = .replicated }),
            .q_norm = RmsNorm.init(store.withPrefix("q_norm"), config.text_config.rms_norm_eps),
            .k_norm = RmsNorm.init(store.withPrefix("k_norm"), config.text_config.rms_norm_eps),
            .num_heads = config.text_config.num_attention_heads,
            .num_kv_heads = config.text_config.num_key_value_heads,
            .head_dim = config.text_config.head_dim,
            .rotary_dim = rotary_dim,
            .rotary_embed = .init(rotary_dim, config.text_config.rope_parameters.rope_theta, config.text_config.rope_parameters.mrope_section),
        };
    }

    pub fn unloadBuffers(self: *zml.Bufferized(SelfAttn)) void {
        zml.Buffer.deinitAll(SelfAttn, self);
    }

    fn projectQAndGate(self: SelfAttn, x: zml.Tensor) struct { zml.Tensor, zml.Tensor } {
        const q_proj = self.q_proj.forward(x, x.dtype()).splitAxis(.dout, .{ .h = self.num_heads, .hd = 2 * self.head_dim });
        const q, var gate = q_proj.chunkExact(.hd, 2);
        gate = gate.merge(.{ .d_out_proj = .{ .h, .hd } });
        return .{ q, gate };
    }

    fn projectKV(self: SelfAttn, x: zml.Tensor) struct { zml.Tensor, zml.Tensor } {
        const num_kv_heads = b: {
            if (self.num_kv_heads > 0) break :b self.num_kv_heads;
            break :b self.num_heads;
        };
        const k = self.k_proj.forward(x, x.dtype()).splitAxis(.dout, .{ .h = num_kv_heads, .hd = self.head_dim });
        const v = self.v_proj.forward(x, x.dtype()).splitAxis(.dout, .{ .h = num_kv_heads, .hd = self.head_dim });
        return .{ k, v };
    }

    fn partitionProjectedKv(kv: zml.Tensor, kv_head_sharding: zml.Sharding.DimSharding) zml.Tensor {
        return switch (kv_head_sharding) {
            .sharded => |heads| blk: {
                const sharded_kv = if (heads.factor != 1) kv.stutter1d(kv.axis(.h), heads.factor) else kv;
                break :blk sharded_kv.withPartitioning(.model, .{ .s = .replicated, .h = .model, .hd = .replicated });
            },
            .replicated => kv.withPartitioning(.model, .{ .s = .replicated, .h = .replicated, .hd = .replicated }),
        };
    }

    fn partitionCachedKv(tensor: zml.Tensor, kv_head_sharding: zml.Sharding.DimSharding) zml.Tensor {
        const cache_tensor = tensor.rename(.{ .s = .k });
        return switch (kv_head_sharding) {
            .sharded => cache_tensor.withPartitioning(.model, .{ .k = .replicated, .h = .model, .hd = .replicated }),
            .replicated => cache_tensor.withPartitioning(.model, .{ .k = .replicated, .h = .replicated, .hd = .replicated }),
        };
    }

    pub fn forward(
        self: SelfAttn,
        x: zml.Tensor,
        token_index: zml.Tensor,
        kv_cache: KvCache.SelfAttnCache,
    ) struct { zml.Tensor, KvCache.SelfAttnCache } {
        const tp = zml.Compiler.current().mesh(.model);
        const x_qkv = x.withPartitioning(tp, .{ .d = .replicated });

        var q, var gate = self.projectQAndGate(x_qkv);
        var k, var v = self.projectKV(x_qkv);
        const kv_head_sharding = tp.shardableDim(k.dim(.h), .model, q.dim(.h));

        k = partitionProjectedKv(k, kv_head_sharding);
        v = partitionProjectedKv(v, kv_head_sharding);
        q = self.q_norm.forward(q.rename(.{ .hd = .d })).rename(.{ .d = .hd });
        k = self.k_norm.forward(k.rename(.{ .hd = .d })).rename(.{ .d = .hd });

        const dtype = q.dtype();
        const position_ids = zml.Tensor.arange(.{ .end = x.dim(.s) }, .i64)
            .withTags(.{.s}).insertAxes(.s, .{.b}).broad(zml.Shape.init(.{ .b = x.dim(.b), .s = x.dim(.s) }, .i64))
            .add(token_index.convert(.i64).broad(zml.Shape.init(.{ .b = x.dim(.b), .s = x.dim(.s) }, .i64)));

        const cos, const sin = self.rotary_embed.getCosAndSin(position_ids, dtype);
        q = self.rotary_embed.applyRope(q, cos, sin);
        k = self.rotary_embed.applyRope(k, cos, sin);

        const new_kv_cache = kv_cache.update(k, v, token_index.convert(.u32));
        k = new_kv_cache.keys().convert(dtype);
        v = new_kv_cache.values().convert(dtype);
        q = q.rename(.{ .s = .q });
        k = partitionCachedKv(k, kv_head_sharding);
        v = partitionCachedKv(v, kv_head_sharding);

        const head_partitioning: zml.attention.Partitioning = switch (kv_head_sharding) {
            .sharded => .head(.model),
            .replicated => .head(.replicated),
        };
        const attn_output = zml.attention.attention(
            q,
            k,
            v,
            token_index,
            zml.attention.Metadata.init(.fromBackend(.stablehlo)),
            zml.attention.Parameters.init(.fromBackend(.stablehlo)),
            zml.Compiler.current().mesh(.model),
            head_partitioning,
        ).rename(.{ .q = .s }).merge(.{ .d_out_proj = .{ .h, .hd } });

        const gated_output = attn_output.mul(gate.sigmoid());
        const projected_output = self.o_proj
            .forward(gated_output.rename(.{ .d_out_proj = .d }), gated_output.dtype())
            .rename(.{ .dout = .d })
            .withPartitioning(tp, .{ .d = .replicated });

        return .{ projected_output, new_kv_cache };
    }
};

pub const TextRotaryEmbedding = struct {
    rope_opts: zml.nn.RopeOpts,
    rotary_dim: i64,
    mrope_section: [3]i64,

    pub fn init(rotary_dim: i64, theta: f32, mrope_section: [3]i64) TextRotaryEmbedding {
        return .{
            .rope_opts = .{
                .layout = .real_im_pass,
                .scaling = .{ .default = .{ .rope_theta = theta } },
            },
            .rotary_dim = rotary_dim,
            .mrope_section = mrope_section,
        };
    }

    pub fn getCosAndSin(self: TextRotaryEmbedding, position_ids: zml.Tensor, dtype: zml.DataType) struct { zml.Tensor, zml.Tensor } {
        const inv_freq = zml.nn.invFreq(self.rotary_dim, self.rope_opts).withTags(.{.hd});

        const freqs_t = position_ids.convert(.f32).outer(inv_freq);

        const emb = zml.Tensor.concatenate(&.{ freqs_t, freqs_t }, -1);
        const cos = emb.cos().convert(dtype);
        const sin = emb.sin().convert(dtype);

        return .{ cos, sin };
    }

    pub fn getCosAndSinInterleaved(
        self: TextRotaryEmbedding,
        position_ids: zml.Tensor,
        dtype: zml.DataType,
    ) struct { zml.Tensor, zml.Tensor } {
        // To be used later in image extension.
        const stacked_position_ids = zml.Tensor.stack(&.{ position_ids, position_ids, position_ids }, 0, .g).convert(.f32);
        const inv_freq = zml.nn.InvFreq(self.rotary_dim, self.rope_opts).withTags(.{.hd});

        var freqs = stacked_position_ids.outer(inv_freq);
        var freqs_t, var freqs_h, var freqs_w = freqs.chunkExact(.g, 3);
        freqs_t = freqs_t.squeeze(.g);
        freqs_h = freqs_h.squeeze(.g);
        freqs_w = freqs_w.squeeze(.g);

        const h_indices = zml.Tensor.iota(zml.Shape.init(.{ .h = self.mrope_section[1] }, .i32), .h).scale(3).addConstant(1);
        const w_indices = zml.Tensor.iota(zml.Shape.init(.{ .h = self.mrope_section[2] }, .i32), .h).scale(3).addConstant(2);

        const h_input = freqs_h.gather(.{ .dh = h_indices }, .{ .indices_are_sorted = true });
        const w_input = freqs_w.gather(.{ .dh = w_indices }, .{ .indices_are_sorted = true });
        freqs_t = freqs_t.scatterSlices(.{ .dh = h_indices }, h_input, .{ .update_fn = zml.Tensor.ScatterOpts.override });
        freqs = freqs_t.scatterSlices(.{ .dh = w_indices }, w_input, .{ .update_fn = zml.Tensor.ScatterOpts.override });

        const emb = zml.Tensor.concatenate(&.{ freqs, freqs }, -1);
        const cos = emb.cos().convert(dtype);
        const sin = emb.sin().convert(dtype);

        return .{ cos, sin };
    }

    fn rotateHalf(x: zml.Tensor) zml.Tensor {
        const half_dim = @divExact(x.dim(-1), 2);
        const x1 = x.slice(-1, .{ .start = 0, .end = half_dim });
        const x2 = x.slice(-1, .{ .start = half_dim, .end = x.dim(-1) });
        return zml.Tensor.concatenate(&.{ x2.negate(), x1 }, -1);
    }

    pub fn applyRope(self: TextRotaryEmbedding, x: zml.Tensor, cos: zml.Tensor, sin: zml.Tensor) zml.Tensor {
        const x_rot = x.slice(-1, .{ .start = 0, .end = self.rotary_dim });
        const x_pass = x.slice(-1, .{ .start = self.rotary_dim, .end = x.dim(-1) });

        const cos_x = cos.insertAxes(.hd, .{.h}).broad(x_rot.shape());
        const sin_x = sin.insertAxes(.hd, .{.h}).broad(x_rot.shape());

        const rotated = x_rot.mul(cos_x).add(rotateHalf(x_rot).mul(sin_x));

        return zml.Tensor.concatenate(&.{ rotated, x_pass }, -1);
    }
};

pub const GatedDeltaNet = struct {
    // The checkpoint stacks the query, key and value channels of `in_proj_qkv` and `conv1d`.
    // Each part is loaded on its own and sharded by heads, see `groupByKeyHead`.
    in_proj_q: zml.nn.Linear,
    in_proj_k: zml.nn.Linear,
    in_proj_v: zml.nn.Linear,
    in_proj_z: zml.nn.Linear,
    in_proj_b: zml.nn.Linear,
    in_proj_a: zml.nn.Linear,
    out_proj: zml.nn.Linear,
    conv1d_q: zml.Tensor,
    conv1d_k: zml.Tensor,
    conv1d_v: zml.Tensor,
    dt_bias: zml.Tensor,
    aLog: zml.Tensor,
    norm: RmsNormGated,

    num_k_heads: i64,
    num_v_heads: i64,
    qk_head_repetition: u32,
    head_k_dim: i64,
    head_v_dim: i64,
    conv_kernel_size: i64,

    fn initProj(store: zml.io.TensorStore.View, partitions: anytype, bias_partitions: anytype) zml.nn.Linear {
        return .fromStore(store, .{ .dout, .d }, .d, .model, partitions, bias_partitions);
    }

    /// Rows `[start, start + count)` of the checkpoint tensor `subkey`.
    fn createRows(store: zml.io.TensorStore.View, subkey: []const u8, tags: anytype, partitioning: anytype, start: i64, count: i64) zml.Tensor {
        const source = store.getSource(subkey) orelse
            stdx.debug.panic("Checkpoint has no tensor named {s}{s}", .{ store.prefix() orelse "", subkey });
        const rows = source.sliceFirstAxis(start, count);
        const shape = rows.shape.withTags(tags).withPartitioning(store.store.mesh(.model), partitioning);
        return store.createBindingFromSources(&.{rows}, shape);
    }

    pub fn init(store: zml.io.TensorStore.View, config: Config) GatedDeltaNet {
        const qk_head_repetition: u32 =
            @intCast(@divExact(config.text_config.linear_num_value_heads, config.text_config.linear_num_key_heads));
        const key_dim = config.text_config.linear_num_key_heads * config.text_config.linear_key_head_dim;
        const value_dim = config.text_config.linear_num_value_heads * config.text_config.linear_value_head_dim;
        const qkv = store.withPrefix("in_proj_qkv");
        const conv = store.withPrefix("conv1d");
        const proj_tags = .{ .dout, .d };
        const proj_partitions = .{ .dout = .model, .d = .replicated };
        const conv_tags = .{ .out, .in, .kernel_size };
        const conv_partitions = .{ .out = .model, .in = .replicated, .kernel_size = .replicated };
        return .{
            .in_proj_q = .fromStoreRows(qkv, proj_tags, .d, .model, proj_partitions, .{ .dout = .model }, .{ .start = 0, .count = key_dim }),
            .in_proj_k = .fromStoreRows(qkv, proj_tags, .d, .model, proj_partitions, .{ .dout = .model }, .{ .start = key_dim, .count = key_dim }),
            .in_proj_v = .fromStoreRows(qkv, proj_tags, .d, .model, proj_partitions, .{ .dout = .model }, .{ .start = 2 * key_dim, .count = value_dim }),
            .in_proj_z = initProj(store.withPrefix("in_proj_z"), .{ .dout = .model, .d = .replicated }, .{ .dout = .model }),
            .in_proj_b = initProj(store.withPrefix("in_proj_b"), .{ .dout = .model, .d = .replicated }, .{ .dout = .model }),
            .in_proj_a = initProj(store.withPrefix("in_proj_a"), .{ .dout = .model, .d = .replicated }, .{ .dout = .model }),
            .out_proj = initProj(store.withPrefix("out_proj"), .{ .dout = .replicated, .d = .model }, .{ .dout = .replicated }),
            .conv1d_q = createRows(conv, "weight", conv_tags, conv_partitions, 0, key_dim),
            .conv1d_k = createRows(conv, "weight", conv_tags, conv_partitions, key_dim, key_dim),
            .conv1d_v = createRows(conv, "weight", conv_tags, conv_partitions, 2 * key_dim, value_dim),
            .dt_bias = store.createTensor("dt_bias", .{.vh}, .model, .{ .vh = .model }),
            .aLog = store.createTensor("A_log", .{.vh}, .model, .{ .vh = .model }),
            .norm = RmsNormGated.init(store.withPrefix("norm"), config.text_config.rms_norm_eps),
            .num_k_heads = config.text_config.linear_num_key_heads,
            .num_v_heads = config.text_config.linear_num_value_heads,
            .qk_head_repetition = qk_head_repetition,
            .head_k_dim = config.text_config.linear_key_head_dim,
            .head_v_dim = config.text_config.linear_value_head_dim,
            .conv_kernel_size = config.text_config.linear_conv_kernel_dim,
        };
    }

    pub fn unloadBuffers(self: *zml.Bufferized(GatedDeltaNet)) void {
        zml.Buffer.deinitAll(GatedDeltaNet, self);
    }

    fn recurrentGatedDeltaRule(
        query: zml.Tensor,
        key: zml.Tensor,
        value: zml.Tensor,
        g: zml.Tensor,
        beta: zml.Tensor,
        initial_state: ?zml.Tensor,
        /// Without it, every position runs and the second result holds the state after each
        /// position along `.step` rather than the last state.
        active_length: ?zml.Tensor,
    ) struct { zml.Tensor, zml.Tensor } {
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(query.dim(.khd))));
        const query_norm = zml.nn.normalizeL2(query.rename(.{ .kh = .vh }), 1e-6);
        const key_norm = zml.nn.normalizeL2(key.rename(.{ .kh = .vh }), 1e-6);

        const query_f32, const key_f32, const value_f32, const alpha_f32, const beta_f32 = .{
            query_norm.convert(.f32).scale(scale).rename(.{ .vh = .h, .khd = .k }),
            key_norm.convert(.f32).rename(.{ .vh = .h, .khd = .k }),
            value.convert(.f32).rename(.{ .vh = .h, .vhd = .v }),
            g.convert(.f32).exp().rename(.{ .vh = .h }),
            beta.convert(.f32).rename(.{ .vh = .h }),
        };

        const initial_recurrent_state = b: {
            if (initial_state) |state| {
                break :b state.convert(.f32).transpose(.{ .b, .vh, .vhd, .khd }).rename(.{ .vh = .h, .vhd = .v, .khd = .k });
            }

            break :b zml.Tensor.constant(zml.DataType.zero(.f32)).broad(zml.Shape.init(.{
                .b = value.dim(.b),
                .h = value.dim(.vh),
                .v = value.dim(.vhd),
                .k = query.dim(.khd),
            }, .f32));
        };

        const length = active_length orelse {
            const result = zml.nn.GatedDeltaNet.forwardWithStates(query_f32, key_f32, value_f32, alpha_f32, beta_f32, .{ .s = initial_recurrent_state });
            return .{
                result.outputs.rename(.{ .h = .vh, .v = .vhd }).convert(query.dtype()),
                result.states.rename(.{ .s = .step }).transpose(.{ .b, .step, .h, .k, .v }).rename(.{ .h = .vh, .k = .khd, .v = .vhd }),
            };
        };
        const result = zml.nn.GatedDeltaNet.forward(
            query_f32,
            key_f32,
            value_f32,
            alpha_f32,
            beta_f32,
            .{ .s = initial_recurrent_state },
            length,
        );

        return .{
            result.outputs.rename(.{ .h = .vh, .v = .vhd }).convert(query.dtype()),
            result.state.s.transpose(.{ .b, .h, .k, .v }).rename(.{ .h = .vh, .k = .khd, .v = .vhd }),
        };
    }

    fn buildUpdatedConvState(input: zml.Tensor, left_pad: i64) zml.Tensor {
        const copy_len = @min(input.dim(.s), left_pad);
        const tail = input.slice(.s, .{ .start = input.dim(.s) - copy_len, .end = input.dim(.s) });
        if (copy_len == left_pad) return tail;

        const padding_shape = zml.Shape.init(.{ .b = input.dim(.b), .s = left_pad - copy_len, .mix = input.dim(.mix) }, input.dtype());
        const padding = zml.Tensor.constant(input.dtype().zero()).broad(padding_shape);
        return zml.Tensor.concatenate(&.{ padding, tail }, .s);
    }

    fn buildUpdatedConvStateFromPrefix(input: zml.Tensor, left_pad: i64, active_length: zml.Tensor) zml.Tensor {
        const padding = zml.Tensor.zeroes(input.shape().setDim(.s, left_pad));
        const padded = zml.Tensor.concatenate(&.{ padding, input }, .s);
        return padded.slice(.s, .dyn(active_length.convert(.i64), left_pad));
    }

    /// Stacks query, key and value channels along `.mix` grouped by key head, as
    /// `[q_0 k_0 v_0 | q_1 k_1 v_1 | ...]` where `v_i` are the value heads that share key head
    /// `i`. Unlike the checkpoint's `[q | k | v]` order, a contiguous shard of `.mix` then holds
    /// whole groups, so each device computes its heads end to end without resharding.
    fn groupByKeyHead(self: GatedDeltaNet, q: zml.Tensor, k: zml.Tensor, v: zml.Tensor, axis: anytype) zml.Tensor {
        const split = .{ .kh = self.num_k_heads, .c = .auto };
        return zml.Tensor.concatenate(&.{ q.splitAxis(axis, split), k.splitAxis(axis, split), v.splitAxis(axis, split) }, .c)
            .merge(.{ .mix = .{ .kh, .c } });
    }

    pub fn forward(self: GatedDeltaNet, x: zml.Tensor, cache: KvCache.GatedDeltaNetCache, active_length: zml.Tensor) struct { zml.Tensor, KvCache.GatedDeltaNetCache } {
        const key_dim = self.num_k_heads * self.head_k_dim;
        const value_dim = self.num_v_heads * self.head_v_dim;
        const conv_dim = 2 * key_dim + value_dim;
        const left_pad = self.conv_kernel_size - 1;

        const x_in = x.withPartitioning(.model, .{ .d = .replicated });
        const projected_qkv = self.projectQkv(x_in);
        const use_cached_state = x.dim(.s) == 1 and left_pad > 0;
        const conv_input = b: {
            if (use_cached_state) break :b zml.Tensor.concatenate(&.{ cache.convState(), projected_qkv }, .s);
            break :b projected_qkv;
        };

        const kernel = self.convKernel();
        const mixed_qkv = if (use_cached_state) convolveCached(conv_input, kernel) else zml.Tensor.conv1d(
            conv_input,
            kernel,
            .{
                .padding = &.{ left_pad, 0 },
                .input_batch_dimension = 0,
                .input_feature_dimension = 2,
                .input_spatial_dimensions = 1,
                .kernel_output_feature_dimension = 0,
                .kernel_input_feature_dimension = 1,
                .kernel_spatial_dimensions = 2,
                .output_batch_dimension = 0,
                .output_feature_dimension = 2,
                .output_spatial_dimensions = 1,
                .feature_group_count = conv_dim,
            },
        );
        const rule = self.ruleInputs(x_in, mixed_qkv);
        const core_attn_out, const last_recurrent_state = recurrentGatedDeltaRule(
            rule.query,
            rule.key,
            rule.value,
            rule.g,
            rule.beta,
            b: {
                if (use_cached_state) break :b cache.recurrentState();
                break :b null;
            },
            active_length,
        );

        const updated_cache = cache.update(
            if (use_cached_state) buildUpdatedConvState(conv_input, left_pad) else buildUpdatedConvStateFromPrefix(projected_qkv, left_pad, active_length),
            last_recurrent_state,
        );
        return .{ self.projectOutput(core_attn_out, rule.z), updated_cache };
    }

    /// `forward` over tokens that follow the cached state. Instead of updating the cache, it
    /// returns the convolution and recurrent states after each token, along `.step`.
    pub fn forwardSteps(self: GatedDeltaNet, x: zml.Tensor, cache: KvCache.GatedDeltaNetCache) struct { zml.Tensor, zml.Tensor, zml.Tensor } {
        const left_pad = self.conv_kernel_size - 1;
        const x_in = x.withPartitioning(.model, .{ .d = .replicated });
        const conv_input = zml.Tensor.concatenate(&.{ cache.convState(), self.projectQkv(x_in) }, .s);
        const rule = self.ruleInputs(x_in, convolveCached(conv_input, self.convKernel()));
        const core_attn_out, const recurrent_states = recurrentGatedDeltaRule(rule.query, rule.key, rule.value, rule.g, rule.beta, cache.recurrentState(), null);

        // The convolution state after token `i` is the `left_pad` inputs that end with it.
        const conv_states = zml.Compiler.current().alloc(zml.Tensor, @intCast(x.dim(.s)));
        for (conv_states, 1..) |*state, end| {
            state.* = conv_input.slice(.s, .{ .start = @intCast(end), .end = @as(i64, @intCast(end)) + left_pad });
        }
        return .{ self.projectOutput(core_attn_out, rule.z), zml.Tensor.stack(conv_states, .s, .step), recurrent_states };
    }

    fn projectQkv(self: GatedDeltaNet, x_in: zml.Tensor) zml.Tensor {
        return self.groupByKeyHead(
            self.in_proj_q.forward(x_in, x_in.dtype()),
            self.in_proj_k.forward(x_in, x_in.dtype()),
            self.in_proj_v.forward(x_in, x_in.dtype()),
            .dout,
        ).withPartitioning(.model, .{ .s = .replicated, .mix = .model });
    }

    fn convKernel(self: GatedDeltaNet) zml.Tensor {
        return self.groupByKeyHead(self.conv1d_q, self.conv1d_k, self.conv1d_v, .out)
            .rename(.{ .mix = .out })
            .withPartitioning(.model, .{ .out = .model });
    }

    /// The causal depthwise convolution of `conv_input`, whose first `kernel_size - 1`
    /// positions are cached context: one output per later position. Each output is a weighted
    /// sum over its kernel window, so the ops stay elementwise and in the fused graph, where a
    /// convolution call does not (oneAPI's oneDNN convolution races with command-buffer replay).
    fn convolveCached(conv_input: zml.Tensor, kernel: zml.Tensor) zml.Tensor {
        const taps = kernel.squeeze(.in).rename(.{ .out = .mix, .kernel_size = .s }).transpose(.{ .s, .mix });
        const kernel_size = taps.dim(.s);
        const windows = zml.Compiler.current().alloc(zml.Tensor, @intCast(conv_input.dim(.s) - kernel_size + 1));
        for (windows, 0..) |*window, start| {
            window.* = conv_input.slice(.s, .{ .start = @intCast(start), .end = @as(i64, @intCast(start)) + kernel_size }).convert(.f32);
        }
        const stacked = zml.Tensor.stack(windows, .s, .t);
        return stacked.mul(taps.convert(.f32).broad(stacked.shape())).sum(.s).squeeze(.s).rename(.{ .t = .s }).convert(conv_input.dtype());
    }

    const RuleInputs = struct {
        query: zml.Tensor,
        key: zml.Tensor,
        value: zml.Tensor,
        g: zml.Tensor,
        beta: zml.Tensor,
        z: zml.Tensor,
    };

    /// The gated delta rule inputs from the convolved `mixed_qkv` and the layer input `x_in`.
    fn ruleInputs(self: GatedDeltaNet, x_in: zml.Tensor, mixed_qkv: zml.Tensor) RuleInputs {
        const activated_qkv = mixed_qkv.silu().withPartitioning(.model, .{ .s = .replicated, .mix = .model });

        const z = self.in_proj_z.forward(x_in, x_in.dtype())
            .splitAxis(.dout, .{ .vh = self.num_v_heads, .vhd = self.head_v_dim });
        const b = self.in_proj_b.forward(x_in, x_in.dtype()).rename(.{ .dout = .vh });
        const a = self.in_proj_a.forward(x_in, x_in.dtype()).rename(.{ .dout = .vh });

        const grouped_qkv = activated_qkv.splitAxis(.mix, .{ .kh = self.num_k_heads, .c = .auto });
        const query = grouped_qkv
            .slice(.c, .{ .start = 0, .end = self.head_k_dim })
            .rename(.{ .c = .khd });
        const key = grouped_qkv
            .slice(.c, .{ .start = self.head_k_dim, .end = 2 * self.head_k_dim })
            .rename(.{ .c = .khd });
        // Value head `kh * qk_head_repetition + r` shares key head `kh`, matching `stutter1d` below.
        const value = grouped_qkv
            .slice(.c, .{ .start = 2 * self.head_k_dim, .end = grouped_qkv.dim(.c) })
            .splitAxis(.c, .{ .r = self.qk_head_repetition, .vhd = self.head_v_dim })
            .merge(.{ .vh = .{ .kh, .r } });

        const beta = b.sigmoid();
        const aLog_type = self.aLog.dtype();
        const g = self.aLog.broad(a.shape()).exp().mul(zml.nn.softplus(a.convert(aLog_type).add(self.dt_bias.convert(aLog_type).broad(a.shape())), .{})).negate();

        return .{
            .query = if (self.qk_head_repetition == 1) query else query.stutter1d(query.axis(.kh), self.qk_head_repetition),
            .key = if (self.qk_head_repetition == 1) key else key.stutter1d(key.axis(.kh), self.qk_head_repetition),
            .value = value,
            .g = g,
            .beta = beta,
            .z = z,
        };
    }

    fn projectOutput(self: GatedDeltaNet, core_attn_out: zml.Tensor, z: zml.Tensor) zml.Tensor {
        const core_attn_out_normed = self.norm
            .forward(
                core_attn_out.rename(.{ .vhd = .d }),
                z.rename(.{ .vhd = .d }),
            )
            .rename(.{ .d = .vhd });

        return self.out_proj
            .forward(core_attn_out_normed.merge(.{ .d = .{ .vh, .vhd } }), core_attn_out_normed.dtype())
            .rename(.{ .dout = .d })
            .withPartitioning(.model, .{ .d = .replicated });
    }
};

/// The multi-token prediction head: from the model's hidden state at a position and the token
/// that follows it, one full attention layer predicts the token after that. Its own hidden state
/// feeds the next prediction, so the head drafts several tokens in a row.
pub const Mtp = struct {
    /// Everything but the final norm, which drafting applies through its `Sampler`.
    block: Block,
    norm: RmsNorm,

    pub const Block = struct {
        pre_fc_norm_embedding: RmsNorm,
        pre_fc_norm_hidden: RmsNorm,
        fc: zml.nn.Linear,
        layer: TransformerLayer,
    };

    pub fn init(store: zml.io.TensorStore.View, config: Config) !Mtp {
        const eps = config.text_config.rms_norm_eps;
        return .{
            .block = .{
                .pre_fc_norm_embedding = .init(store.withPrefix("pre_fc_norm_embedding"), eps),
                .pre_fc_norm_hidden = .init(store.withPrefix("pre_fc_norm_hidden"), eps),
                .fc = .fromStore(store.withPrefix("fc"), .{ .dout, .d }, .d, .model, .{ .dout = .model, .d = .replicated }, .{ .dout = .model }),
                .layer = try .initType(store.withPrefix("layers").withLayer(0), config, .full_attention),
            },
            .norm = .init(store.withPrefix("norm"), eps),
        };
    }

    pub fn unloadBuffers(self: *zml.Bufferized(Mtp)) void {
        RmsNorm.unloadBuffers(&self.block.pre_fc_norm_embedding);
        RmsNorm.unloadBuffers(&self.block.pre_fc_norm_hidden);
        zml.nn.Linear.unloadBuffers(&self.block.fc);
        TransformerLayer.unloadBuffers(&self.block.layer);
        RmsNorm.unloadBuffers(&self.norm);
    }

    pub const DraftInput = struct {
        block: Block,
        /// Normalizes `hidden`: the model's final norm for its hidden states, or `Mtp.norm` for
        /// the head's own.
        hidden_norm: RmsNorm,
        /// Samples with `Mtp.norm` and the model's `lm_head`.
        sampler: Sampler,
        /// Hidden states before `hidden_norm`, one per position from `token_index`.
        hidden: zml.Tensor,
        /// `EmbedTokens.forward` of the token that follows each position of `hidden`. Taking the
        /// embeddings rather than the tokens leaves out the embedding table, which can be the
        /// sampler's `lm_head` too.
        embedded: zml.Tensor,
        token_index: zml.Tensor,
        /// Positions to use; the draft follows the last of them.
        active_length: zml.Tensor,
        cache: KvCache.SelfAttnCache,
        rng: zml.Tensor.Rng,
    };

    pub const DraftOutput = struct {
        /// The drafted token, after the last active position's token.
        tokens: zml.Tensor,
        /// The head's hidden state at the last active position, to draft the next token.
        hidden: zml.Tensor,
        k: zml.Tensor,
        v: zml.Tensor,
        rng: zml.Tensor.Rng,
    };

    pub fn draft(input: DraftInput) DraftOutput {
        const self = input.block;
        const embedded = input.embedded.withPartitioning(.model, .{ .d = .replicated });
        const hidden = input.hidden_norm.forward(input.hidden.withPartitioning(.model, .{ .d = .replicated }));
        const fused = zml.Tensor.concatenate(&.{
            self.pre_fc_norm_embedding.forward(embedded),
            self.pre_fc_norm_hidden.forward(hidden),
        }, .d);
        const x = self.fc.forward(fused, fused.dtype()).rename(.{ .dout = .d }).withPartitioning(.model, .{ .d = .replicated });

        const layer_output = TransformerLayer.forwardSelfAttn(.{
            .layer = self.layer,
            .hidden = x,
            .token_index = input.token_index,
            .cache = input.cache,
        });
        const last_index = input.active_length.convert(.i32).addConstant(-1);
        const last_hidden = layer_output.hidden.slice(.s, .dyn(last_index, 1));

        const sampled = Sampler.sampleEveryToken(.{ .sampler = input.sampler, .hidden = last_hidden, .rng = input.rng });
        return .{ .tokens = sampled.tokens, .hidden = last_hidden, .k = layer_output.k, .v = layer_output.v, .rng = sampled.rng };
    }
};

pub const RmsNorm = struct {
    weight: zml.Tensor,
    eps: f32 = 1e-6,

    pub fn init(store: zml.io.TensorStore.View, eps: f32) RmsNorm {
        return .{ .weight = store.createTensor("weight", .{.d}, .model, .{ .d = .replicated }), .eps = eps };
    }

    pub fn unloadBuffers(self: *zml.Bufferized(RmsNorm)) void {
        self.weight.deinit();
    }

    pub fn forward(self: RmsNorm, x: zml.Tensor) zml.Tensor {
        const x_f32 = x.convert(.f32);
        const weight_f32 = self.weight.convert(.f32);

        const normalized = zml.nn.rmsNorm(x_f32, .d, self.eps);
        return normalized.mul(weight_f32.broad(x.shape())).add(normalized).convert(x.dtype());
    }
};

pub const RmsNormGated = struct {
    weight: zml.Tensor,
    eps: f32 = 1e-6,

    pub fn init(store: zml.io.TensorStore.View, eps: f32) RmsNormGated {
        return .{ .weight = store.createTensor("weight", .{.d}, .model, .{ .d = .replicated }), .eps = eps };
    }

    pub fn unloadBuffers(self: *zml.Bufferized(RmsNormGated)) void {
        self.weight.deinit();
    }

    pub fn forward(self: RmsNormGated, x: zml.Tensor, gate: zml.Tensor) zml.Tensor {
        const x_f32 = x.convert(.f32);
        const gate_f32 = gate.convert(.f32);
        const weight_f32 = self.weight.convert(.f32);

        const normalized = zml.nn.rmsNorm(x_f32, .d, self.eps);
        const output = normalized.mul(weight_f32.broad(x.shape()));

        const gated_output = output.mul(gate_f32.silu());
        return gated_output.convert(x.dtype());
    }
};

pub const KvCache = struct {
    layer_types: []const LayerType,
    self_attn: SelfAttnCache,
    gated_delta_net: GatedDeltaNetCache,

    pub const SelfAttnCache = struct {
        k: zml.Tensor,
        v: zml.Tensor,
        layer_index: zml.Tensor,

        pub const Buffers = zml.Bufferized(SelfAttnCache);

        pub fn init(config: Config, batch_dim: i64, max_seq_len: i64, dtype: zml.DataType, tp: *const zml.Mesh) SelfAttnCache {
            return initLayers(config, countLayers(config.text_config.layer_types, .full_attention), batch_dim, max_seq_len, dtype, tp);
        }

        pub fn initLayers(config: Config, num_self_attn_layers: i64, batch_dim: i64, max_seq_len: i64, dtype: zml.DataType, tp: *const zml.Mesh) SelfAttnCache {
            const kv_shape = zml.Shape.init(.{
                .b = batch_dim,
                .layer = num_self_attn_layers,
                .s = max_seq_len,
                .h = config.text_config.num_key_value_heads,
                .hd = config.text_config.head_dim,
            }, dtype);
            const kv_head_sharding = tp.shardableDim(kv_shape.dim(.h), .model, config.text_config.num_attention_heads);
            const sharded_kv_shape = switch (kv_head_sharding) {
                .sharded => |heads| kv_shape.setDim(.h, heads.dim).withPartitioning(tp, .{ .h = .model }),
                .replicated => kv_shape.withPartitioning(tp, .{ .h = .replicated }),
            };
            return .{
                .k = .fromShape(sharded_kv_shape),
                .v = .fromShape(sharded_kv_shape),
                .layer_index = .init(.{}, .u32),
            };
        }

        pub fn initBuffer(kv: SelfAttnCache, io: std.Io, platform: *const zml.Platform) !SelfAttnCache.Buffers {
            return .{
                .k = try zml.Buffer.uninitialized(io, platform, kv.k.shape(), .{}),
                .v = try zml.Buffer.uninitialized(io, platform, kv.v.shape(), .{}),
                .layer_index = try zml.Buffer.scalar(io, platform, 0, .u32),
            };
        }

        pub fn deinitBuffer(kv: *SelfAttnCache.Buffers) void {
            kv.k.deinit();
            kv.v.deinit();
            kv.layer_index.deinit();
        }

        pub fn keys(kv: SelfAttnCache) zml.Tensor {
            return kv.k.slice(.layer, .dynSingle(kv.layer_index));
        }

        pub fn values(kv: SelfAttnCache) zml.Tensor {
            return kv.v.slice(.layer, .dynSingle(kv.layer_index));
        }

        pub fn update(kv: SelfAttnCache, new_k: zml.Tensor, new_v: zml.Tensor, token_index: ?zml.Tensor) SelfAttnCache {
            const k_shape = kv.k.shape().drop(.layer);
            var layer = kv.layer_index;
            if (token_index) |idx| {
                layer = layer.broad(idx.shape());
                return .{
                    .k = kv.k.scatterSlices(
                        .{ .layer = layer, .s = idx },
                        new_k.convert(kv.k.dtype()).transpose(k_shape),
                        .{ .indices_are_sorted = true, .update_fn = zml.Tensor.ScatterOpts.override },
                    ).reuseBuffer(kv.k),
                    .v = kv.v.scatterSlices(
                        .{ .layer = layer, .s = idx },
                        new_v.convert(kv.v.dtype()).transpose(k_shape),
                        .{ .indices_are_sorted = true, .update_fn = zml.Tensor.ScatterOpts.override },
                    ).reuseBuffer(kv.v),
                    .layer_index = kv.layer_index,
                };
            }

            return .{
                .k = kv.k.scatterSlices(
                    .{ .layer = layer },
                    new_k.convert(kv.k.dtype()).transpose(k_shape),
                    .{ .indices_are_sorted = true, .update_fn = zml.Tensor.ScatterOpts.override },
                ).reuseBuffer(kv.k),
                .v = kv.v.scatterSlices(
                    .{ .layer = layer },
                    new_v.convert(kv.v.dtype()).transpose(k_shape),
                    .{ .indices_are_sorted = true, .update_fn = zml.Tensor.ScatterOpts.override },
                ).reuseBuffer(kv.v),
                .layer_index = kv.layer_index,
            };
        }
        pub fn atLayer(kv: SelfAttnCache, layer_index: usize) SelfAttnCache {
            return .{
                .k = kv.k,
                .v = kv.v,
                .layer_index = zml.Tensor.scalar(layer_index, .u32),
            };
        }

        pub fn reuseBuffer(kv: SelfAttnCache, other: SelfAttnCache) SelfAttnCache {
            return .{
                .k = kv.k.reuseBuffer(other.k),
                .v = kv.v.reuseBuffer(other.v),
                .layer_index = kv.layer_index.reuseBuffer(other.layer_index),
            };
        }
    };

    pub const GatedDeltaNetCache = struct {
        conv_state: zml.Tensor,
        recurrent_state: zml.Tensor,
        layer_index: zml.Tensor,

        pub const Buffers = zml.Bufferized(GatedDeltaNetCache);

        pub fn init(config: Config, batch_dim: i64, conv_dtype: zml.DataType, recurrent_dtype: zml.DataType, tp: *const zml.Mesh) GatedDeltaNetCache {
            const num_linear_attn_layers = countLayers(config.text_config.layer_types, .linear_attention);
            const conv_dim =
                2 * config.text_config.linear_num_key_heads * config.text_config.linear_key_head_dim +
                config.text_config.linear_num_value_heads * config.text_config.linear_value_head_dim;
            const conv_state_shape = zml.Shape.init(.{
                .b = batch_dim,
                .layer = num_linear_attn_layers,
                .s = config.text_config.linear_conv_kernel_dim - 1,
                .mix = conv_dim,
            }, conv_dtype);
            const recurrent_state_shape = zml.Shape.init(.{
                .b = batch_dim,
                .layer = num_linear_attn_layers,
                .vh = config.text_config.linear_num_value_heads,
                .khd = config.text_config.linear_key_head_dim,
                .vhd = config.text_config.linear_value_head_dim,
            }, recurrent_dtype);
            const sharded_conv_state_shape = conv_state_shape.withPartitioning(tp, .{ .mix = .model });
            const sharded_recurrent_state_shape = recurrent_state_shape.withPartitioning(tp, .{ .vh = .model });
            return .{
                .conv_state = zml.Tensor.fromShape(sharded_conv_state_shape),
                .recurrent_state = zml.Tensor.fromShape(sharded_recurrent_state_shape),
                .layer_index = .init(.{}, .u32),
            };
        }

        pub fn initBuffer(self: GatedDeltaNetCache, io: std.Io, platform: *const zml.Platform) !GatedDeltaNetCache.Buffers {
            return .{
                .conv_state = try zml.Buffer.uninitialized(io, platform, self.conv_state.shape(), .{}),
                .recurrent_state = try zml.Buffer.uninitialized(io, platform, self.recurrent_state.shape(), .{}),
                .layer_index = try zml.Buffer.scalar(io, platform, 0, .u32),
            };
        }

        pub fn deinitBuffer(self: *GatedDeltaNetCache.Buffers) void {
            self.conv_state.deinit();
            self.recurrent_state.deinit();
            self.layer_index.deinit();
        }

        pub fn convState(self: GatedDeltaNetCache) zml.Tensor {
            return self.conv_state.slice(.layer, .dynSingle(self.layer_index));
        }

        pub fn recurrentState(self: GatedDeltaNetCache) zml.Tensor {
            return self.recurrent_state.slice(.layer, .dynSingle(self.layer_index));
        }

        pub fn update(self: GatedDeltaNetCache, new_conv_state: ?zml.Tensor, new_recurrent_state: ?zml.Tensor) GatedDeltaNetCache {
            const conv_state = b: {
                if (new_conv_state) |state| {
                    break :b self.conv_state.scatterSlices(
                        .{ .layer = self.layer_index },
                        state.convert(self.conv_state.dtype()).transpose(self.conv_state.shape().drop(.layer)),
                        .{ .indices_are_sorted = true, .update_fn = zml.Tensor.ScatterOpts.override },
                    ).reuseBuffer(self.conv_state);
                }

                break :b self.conv_state;
            };

            const recurrent_state = b: {
                if (new_recurrent_state) |state| {
                    break :b self.recurrent_state.scatterSlices(
                        .{ .layer = self.layer_index },
                        state.convert(self.recurrent_state.dtype()).transpose(self.recurrent_state.shape().drop(.layer)),
                        .{ .indices_are_sorted = true, .update_fn = zml.Tensor.ScatterOpts.override },
                    ).reuseBuffer(self.recurrent_state);
                }

                break :b self.recurrent_state;
            };

            return .{
                .conv_state = conv_state,
                .recurrent_state = recurrent_state,
                .layer_index = self.layer_index,
            };
        }

        pub fn atLayer(self: GatedDeltaNetCache, layer_index: usize) GatedDeltaNetCache {
            return .{
                .conv_state = self.conv_state,
                .recurrent_state = self.recurrent_state,
                .layer_index = zml.Tensor.scalar(layer_index, .u32),
            };
        }

        pub fn reuseBuffer(self: GatedDeltaNetCache, other: GatedDeltaNetCache) GatedDeltaNetCache {
            return .{
                .conv_state = self.conv_state.reuseBuffer(other.conv_state),
                .recurrent_state = self.recurrent_state.reuseBuffer(other.recurrent_state),
                .layer_index = self.layer_index.reuseBuffer(other.layer_index),
            };
        }
    };

    /// The `GatedDeltaNetCache` states after each token of a speculative verification, along
    /// `.step`, until the number of accepted draft tokens says which one to keep.
    pub const GatedDeltaNetSteps = struct {
        conv_state: zml.Tensor,
        recurrent_state: zml.Tensor,

        pub fn init(cache: GatedDeltaNetCache, steps: i64) GatedDeltaNetSteps {
            return .{
                .conv_state = .fromShape(cache.conv_state.shape().insert(.s, .{ .step = steps })),
                .recurrent_state = .fromShape(cache.recurrent_state.shape().insert(.vh, .{ .step = steps })),
            };
        }

        pub fn initBuffer(self: GatedDeltaNetSteps, io: std.Io, platform: *const zml.Platform) !zml.Bufferized(GatedDeltaNetSteps) {
            return .{
                .conv_state = try zml.Buffer.uninitialized(io, platform, self.conv_state.shape(), .{}),
                .recurrent_state = try zml.Buffer.uninitialized(io, platform, self.recurrent_state.shape(), .{}),
            };
        }

        pub fn deinitBuffer(self: *zml.Bufferized(GatedDeltaNetSteps)) void {
            self.conv_state.deinit();
            self.recurrent_state.deinit();
        }

        /// Stores one layer's states, shaped like `GatedDeltaNet.forwardSteps` returns them.
        pub fn update(self: GatedDeltaNetSteps, layer_index: zml.Tensor, conv_states: zml.Tensor, recurrent_states: zml.Tensor) GatedDeltaNetSteps {
            return .{
                .conv_state = self.conv_state.scatterSlices(
                    .{ .layer = layer_index },
                    conv_states.convert(self.conv_state.dtype()).transpose(self.conv_state.shape().drop(.layer)),
                    .{ .indices_are_sorted = true, .update_fn = zml.Tensor.ScatterOpts.override },
                ).reuseBuffer(self.conv_state),
                .recurrent_state = self.recurrent_state.scatterSlices(
                    .{ .layer = layer_index },
                    recurrent_states.convert(self.recurrent_state.dtype()).transpose(self.recurrent_state.shape().drop(.layer)),
                    .{ .indices_are_sorted = true, .update_fn = zml.Tensor.ScatterOpts.override },
                ).reuseBuffer(self.recurrent_state),
            };
        }

        pub const SelectInput = struct {
            steps: GatedDeltaNetSteps,
            conv_state: zml.Tensor,
            recurrent_state: zml.Tensor,
            step: zml.Tensor,
        };

        pub const SelectOutput = struct {
            conv_state: zml.Tensor,
            recurrent_state: zml.Tensor,
        };

        /// Overwrites the cache states of every layer with their states after token `step`.
        pub fn select(input: SelectInput) SelectOutput {
            return .{
                .conv_state = input.steps.conv_state.slice(.step, .dynSingle(input.step)).reuseBuffer(input.conv_state),
                .recurrent_state = input.steps.recurrent_state.slice(.step, .dynSingle(input.step)).reuseBuffer(input.recurrent_state),
            };
        }
    };

    pub fn init(
        config: Config,
        batch_dim: i64,
        max_seq_len: i64,
        cache_dtype: zml.DataType,
        recurrent_dtype: zml.DataType,
        tp: *const zml.Mesh,
    ) KvCache {
        return .{
            .layer_types = config.text_config.layer_types,
            .self_attn = .init(config, batch_dim, max_seq_len, cache_dtype, tp),
            .gated_delta_net = .init(config, batch_dim, cache_dtype, recurrent_dtype, tp),
        };
    }

    pub fn initBuffer(self: KvCache, io: std.Io, platform: *const zml.Platform) !zml.Bufferized(KvCache) {
        return .{
            .self_attn = try self.self_attn.initBuffer(io, platform),
            .gated_delta_net = try self.gated_delta_net.initBuffer(io, platform),
        };
    }

    pub fn deinitBuffer(self: *zml.Bufferized(KvCache)) void {
        SelfAttnCache.deinitBuffer(&self.self_attn);
        GatedDeltaNetCache.deinitBuffer(&self.gated_delta_net);
    }

    pub fn reuseBuffer(self: KvCache, other: KvCache) KvCache {
        return .{
            .layer_types = self.layer_types,
            .self_attn = self.self_attn.reuseBuffer(other.self_attn),
            .gated_delta_net = self.gated_delta_net.reuseBuffer(other.gated_delta_net),
        };
    }

    pub const LayerView = struct {
        parent: KvCache,
        cache: union(enum) {
            self_attn: SelfAttnCache,
            linear_attn: GatedDeltaNetCache,
        },
    };

    pub fn atLayer(self: KvCache, layer_index: usize) LayerView {
        return switch (denseIndex(self.layer_types, layer_index)) {
            .full_attention => |dense_index| .{
                .parent = self,
                .cache = .{ .self_attn = self.self_attn.atLayer(dense_index.layer_dense_index) },
            },
            .linear_attention => |dense_index| .{
                .parent = self,
                .cache = .{ .linear_attn = self.gated_delta_net.atLayer(dense_index.layer_dense_index) },
            },
        };
    }

    fn countLayers(layer_types: []const LayerType, layer_type: LayerType) i64 {
        return @intCast(std.mem.countScalar(LayerType, layer_types, layer_type));
    }

    fn denseIndex(layer_types: []const LayerType, layer_index: usize) union(enum) {
        full_attention: struct { layer_dense_index: usize },
        linear_attention: struct { layer_dense_index: usize },
    } {
        var self_attn_layer_index: usize = 0;
        var linear_attn_layer_index: usize = 0;
        for (layer_types[0..layer_index]) |layer_type| {
            switch (layer_type) {
                .full_attention => self_attn_layer_index += 1,
                .linear_attention => linear_attn_layer_index += 1,
            }
        }
        return switch (layer_types[layer_index]) {
            .full_attention => .{ .full_attention = .{ .layer_dense_index = self_attn_layer_index } },
            .linear_attention => .{ .linear_attention = .{ .layer_dense_index = linear_attn_layer_index } },
        };
    }
};
