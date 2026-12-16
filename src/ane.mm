#import <CoreML/CoreML.h>
#include "ane.h"
#include "mode.h"
#include "gguf.h"
#include "stages.h"
#include "layout.h"
#include <algorithm>
#include <cstring>
#include <deque>
#include <future>
#include <mutex>
#include <stdexcept>
#include <tuple>

namespace irodori {
namespace {

std::runtime_error failure(NSString * context, NSError * error) {
    return std::runtime_error([[NSString stringWithFormat:@"%@ (%@)", context, error.localizedDescription] UTF8String]);
}

struct Graph {
    NSURL * url = nil;
    MLModel * model = nil;

    Graph() = default;
    Graph(NSURL * directory, NSString * name, MLModelConfiguration * config) {
        url = [directory URLByAppendingPathComponent:[name stringByAppendingString:@".mlmodelc"]];
        NSError * error = nil;
        model = [MLModel modelWithContentsOfURL:url configuration:config error:&error];
        if (!model) throw failure(url.lastPathComponent, error);
    }

    void validateInput(NSString * key, int channels, int length) const {
        auto a = model.modelDescription.inputDescriptionsByName[key].multiArrayConstraint;
        if (!a || a.dataType != MLMultiArrayDataTypeFloat16 || ![a.shape isEqual:@[@1, @(channels), @1, @(length)]])
            throw std::runtime_error("unexpected Core ML input signature for " + std::string(url.lastPathComponent.UTF8String));
    }

    void validateOutput(NSString * key, int channels, int length) const {
        auto a = model.modelDescription.outputDescriptionsByName[key].multiArrayConstraint;
        if (!a || a.dataType != MLMultiArrayDataTypeFloat16 || ![a.shape isEqual:@[@1, @(channels), @1, @(length)]])
            throw std::runtime_error("unexpected Core ML output signature for " + std::string(url.lastPathComponent.UTF8String));
    }

    Graph(NSURL * directory, NSString * name, int dim, int outputs, int tile, MLModelConfiguration * config, int rate = 1)
        : Graph(directory, name, config) {
        validateInput(@"x", dim, tile);
        validateOutput(@"y", outputs, tile * rate);
    }

    int countANE(MLModelConfiguration * config, int & total, NSString * fnName = @"main") const {
        dispatch_semaphore_t done = dispatch_semaphore_create(0);
        __block MLComputePlan * plan = nil;
        __block NSError * problem = nil;
        [MLComputePlan loadContentsOfURL:url configuration:config completionHandler:^(MLComputePlan * p, NSError * e) {
            plan = p;
            problem = e;
            dispatch_semaphore_signal(done);
        }];
        dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
        if (!plan) throw failure(url.lastPathComponent, problem);
        int count = 0;
        MLModelStructureProgramFunction * fn = plan.modelStructure.program.functions[fnName];
        if (!fn) fn = plan.modelStructure.program.functions.allValues.firstObject;
        for (MLModelStructureProgramOperation * op in fn.block.operations) {
            if (![[op.operatorName componentsSeparatedByString:@"."].lastObject isEqualToString:@"conv"]) continue;
            total++;
            auto usage = [plan computeDeviceUsageForMLProgramOperation:op];
            if ([usage.preferredComputeDevice isKindOfClass:MLNeuralEngineComputeDevice.class]) count++;
        }
        return count;
    }
};
}

struct Ane::Impl {
    int tile, dim, hidden, latent_dim = 0, num_layers = 0, heads = 0;
    int output_dim = 0;
    MLMultiArray * decoder_length = nil;
    Graph full_decoder;
    bool is_fused = false;
    bool is_multi = false;
    bool is_full = false;
    bool is_int8_weights = false;
    bool is_decoder_int8_weights = false;
    uint64_t predictions = 0;
    NSURL * root_url = nil;
    MLModelConfiguration * config;
    MLMultiArray * input;
    MLDictionaryFeatureProvider * provider;
    std::vector<Graph> qkvg, ffn;
    std::vector<Graph> bridges;
    Graph tail_graph;
    MLMultiArray * y_input = nil;
    MLMultiArray * mod_bridge = nil;
    MLMultiArray * mod_tail = nil;
    NSMutableArray<MLMultiArray *> * x_tiles = nil;
    int step_rows = 0;

    struct FullBucket {
        int B = 0, S = 0, C = 0;
        std::string name;
        std::mutex load_mutex;
        bool loaded = false;
        MLModelConfiguration * cfg = nil;
        Graph graph;
        MLMultiArray * x_arr = nil;
        MLMultiArray * kc_arr = nil;
        MLMultiArray * vc_arr = nil;
        MLMultiArray * mask_arr = nil;
        MLMultiArray * cos_arr = nil;
        MLMultiArray * sin_arr = nil;
        MLMultiArray * mods_arr = nil;
        MLDictionaryFeatureProvider * prov = nil;
        // Cached condition signature so 40-step sampling packs kc/vc/mask/cos/sin only once.
        uint64_t cached_generation = 0;
        int64_t cached_frames = -1;
        const float * cached_cos = nullptr;
        const float * cached_sin = nullptr;
        std::vector<std::tuple<const float *, const float *, int64_t, float>> cached_conds;
    };
    std::deque<FullBucket> full_buckets;
    int default_full_bucket = -1;

    struct Bucket {
        int tile = 0;
        bool loaded = false;
        MLModelConfiguration * cfg = nil;
        Graph qkvg0;
        std::vector<Graph> bridges;
        Graph tail_graph;
        MLMultiArray * x0_input = nil;
        MLDictionaryFeatureProvider * x0_provider = nil;
        MLMultiArray * y_input = nil;
    };
    std::vector<Bucket> buckets;
    int active_bucket = -1;
    int default_bucket = -1;

    struct Decoder {
        int tile, halo, rate, inputs, outputs;
        Graph graph;
        MLMultiArray * input;
        MLDictionaryFeatureProvider * provider;
    };
    std::vector<Decoder> decoder;
    int decoder_tail = 0;  // 0: v2, 1: v3 (res2+3), 2: v4 (full stage2+3)

    void loadFullBucket(FullBucket & fb) {
        // Only initialization can overlap synthesis. Each function publishes its own
        // buffers once, then only the synthesis thread uses them.
        std::lock_guard<std::mutex> lock(fb.load_mutex);
        if (fb.loaded) return;
        @autoreleasepool {
            const int head_dim = dim / heads;
            MLModelConfiguration * c = [MLModelConfiguration new];
            c.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
            // Let Core ML open the program's default function without a named override.
            if (&fb != &full_buckets.at(default_full_bucket))
                c.functionName = [NSString stringWithUTF8String:fb.name.c_str()];
            fb.cfg = c;
            fb.graph = Graph(root_url, @"dit", c);
            fb.graph.validateInput(@"x", latent_dim, fb.B * fb.S);
            fb.graph.validateOutput(@"v", output_dim, fb.B * fb.S);
            NSError * error = nil;
            auto makeArr = [&](NSArray<NSNumber *> * shape, NSString * tag) -> MLMultiArray * {
                MLMultiArray * a = [[MLMultiArray alloc] initWithShape:shape dataType:MLMultiArrayDataTypeFloat16 error:&error];
                if (!a) throw failure(tag, error);
                return a;
            };
            fb.x_arr = makeArr(@[@1, @(latent_dim), @1, @(fb.B * fb.S)], @"full x");
            fb.kc_arr = makeArr(@[@(num_layers * fb.B), @(heads), @(fb.C), @(head_dim)], @"full kc");
            fb.vc_arr = makeArr(@[@(num_layers * fb.B), @(heads), @(fb.C), @(head_dim)], @"full vc");
            fb.mask_arr = makeArr(@[@(fb.B), @1, @(fb.S), @(fb.S + fb.C)], @"full mask");
            fb.cos_arr = makeArr(@[@1, @1, @(head_dim / 2), @1, @(fb.S)], @"full cos");
            fb.sin_arr = makeArr(@[@1, @1, @(head_dim / 2), @1, @(fb.S)], @"full sin");
            fb.mods_arr = makeArr(@[@1, @(num_layers * 6 * dim), @1, @1], @"full mods");
            fb.prov = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{
                @"x": fb.x_arr, @"kc": fb.kc_arr, @"vc": fb.vc_arr,
                @"mask": fb.mask_arr, @"cos_t": fb.cos_arr, @"sin_t": fb.sin_arr, @"mods": fb.mods_arr
            } error:&error];
            if (!fb.prov) throw failure(@"full provider", error);
            fb.loaded = true;
        }
    }

    int findFullBucket(int wantB, int64_t frames, int64_t maxCond) const {
        int best = -1;
        int64_t bestCost = INT64_MAX;
        for (int i = 0; i < (int)full_buckets.size(); ++i) {
            const auto & fb = full_buckets[i];
            if (fb.B == wantB && fb.S >= frames && fb.C >= maxCond) {
                const int64_t cost = (int64_t)fb.S * 10000 + fb.C;
                if (cost < bestCost) {
                    bestCost = cost;
                    best = i;
                }
            }
        }
        return best;
    }

    void loadBucket(Bucket & b) {
        if (b.loaded) return;
        @autoreleasepool {
            MLModelConfiguration * c = [MLModelConfiguration new];
            c.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
            if (is_multi) c.functionName = [NSString stringWithFormat:@"t%d", b.tile];
            b.cfg = c;
            b.qkvg0 = Graph(root_url, @"qkvg_0", dim, dim * 4, b.tile, c);
            b.bridges.clear();
            b.bridges.reserve(num_layers - 1);
            for (int i = 0; i < num_layers - 1; ++i) {
                @autoreleasepool {
                    Graph g(root_url, [NSString stringWithFormat:@"bridge_%d", i], c);
                    g.validateInput(@"x", dim, b.tile);
                    g.validateInput(@"y", dim, b.tile);
                    g.validateInput(@"mod", dim * 6, 1);
                    g.validateOutput(@"x_out", dim, b.tile);
                    g.validateOutput(@"qkvg", dim * 4, b.tile);
                    b.bridges.push_back(std::move(g));
                }
            }
            {
                Graph g(root_url, [NSString stringWithFormat:@"tail_%d", num_layers - 1], c);
                g.validateInput(@"x", dim, b.tile);
                g.validateInput(@"y", dim, b.tile);
                g.validateInput(@"mod", dim * 4, 1);
                g.validateOutput(@"v", latent_dim, b.tile);
                b.tail_graph = std::move(g);
            }
            NSError * error = nil;
            b.x0_input = [[MLMultiArray alloc] initWithShape:@[@1, @(dim), @1, @(b.tile)] dataType:MLMultiArrayDataTypeFloat16 error:&error];
            if (!b.x0_input) throw failure(@"Core ML bucket x0_input", error);
            b.x0_provider = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x": b.x0_input} error:&error];
            if (!b.x0_provider) throw failure(@"Core ML bucket x0_provider", error);
            b.y_input = [[MLMultiArray alloc] initWithShape:@[@1, @(dim), @1, @(b.tile)] dataType:MLMultiArrayDataTypeFloat16 error:&error];
            if (!b.y_input) throw failure(@"Core ML bucket y_input", error);
            b.loaded = true;
        }
    }

    int selectBucket(int rows) {
        if (!is_multi || buckets.size() <= 1) return default_bucket;
        int best = default_bucket;
        int best_work = INT_MAX;
        int best_calls = INT_MAX;
        for (int i = 0; i < (int)buckets.size(); ++i) {
            const int t = buckets[i].tile;
            const int calls = (rows + t - 1) / t;
            const int work = calls * t;
            if (calls < best_calls || (calls == best_calls && work < best_work)) {
                best = i;
                best_calls = calls;
                best_work = work;
            }
        }
        return best;
    }

    Impl(const Gguf & model, const std::string & directory, const std::string & decoder_directory, int mode_width) {
        const bool pdd2 = model.pdd_steps() == 2;
        if (mode_width && (decoder_directory.empty() || mode_width != (pdd2 ? 384 : 768)))
            throw std::runtime_error("wrong model for synthesis mode");
        if (!decoder_directory.empty() && !pdd2 && (model.str("irodori-tts.flow") != "meanflow" ||
            model.u64("irodori-tts.latent_dim") != 32 || model.pdd_steps()))
            throw std::runtime_error("--decoder requires v5-mf or pdd2");
        NSURL * root = [NSURL fileURLWithPath:[NSString stringWithUTF8String:directory.c_str()] isDirectory:YES];
        root_url = root;
        NSData * data = [NSData dataWithContentsOfURL:[root URLByAppendingPathComponent:@"manifest.json"]];
        if (!data) throw std::runtime_error("missing " + directory + "/manifest.json. Run tools/export.py on the GGUF or use --cpu.");
        NSDictionary * m = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        if (![m isKindOfClass:NSDictionary.class] ||
            !([m[@"version"] isEqual:@1] || [m[@"version"] isEqual:@2] || [m[@"version"] isEqual:@3] || [m[@"version"] isEqual:@4]) ||
            ![m[@"dim"] isEqual:@(model.u64("irodori-tts.dit.dim"))] ||
            ![m[@"layers"] isEqual:@(model.u64("irodori-tts.dit.num_layers"))] ||
            ![m[@"flow"] isEqual:[NSString stringWithUTF8String:model.str("irodori-tts.flow").c_str()]] ||
            ![m[@"tile"] isKindOfClass:NSNumber.class] ||
            ![m[@"sha256"] isKindOfClass:NSString.class])
            throw std::runtime_error("Core ML manifest does not match GGUF");
        const int ver = [m[@"version"] intValue];
        is_full = ver == 4;
        is_fused = ver == 2 || ver == 3;
        is_multi = ver == 3;
        is_int8_weights = [m[@"weight_precision"] isEqual:@"int8"];
        NSString * expectedSha = m[@"sha256"];
        auto shaFuture = std::async(std::launch::async, [&] { return model.sha256(); });
        tile = [m[@"tile"] intValue];
        dim = [m[@"dim"] intValue];
        heads = (int)model.u64("irodori-tts.dit.num_heads");
        latent_dim = (int)model.u64("irodori-tts.latent_dim");
        output_dim = latent_dim * std::max(1, model.pdd_steps());
        if (model.pdd_steps() && !is_full) throw std::runtime_error("PDD requires a full DiT bundle");
        num_layers = [m[@"layers"] intValue];
        hidden = (int)model.tensor("dit.blk.0.ffn_gate").ne.at(1);
        if (tile < 4 || tile > 2048 || dim != 1280) throw std::runtime_error("invalid projection dimensions");
        config = [MLModelConfiguration new];
        config.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        NSError * error = nil;
        if (is_full) {
            NSArray * arr = m[@"buckets"];
            NSString * defName = m[@"default_function"];
            if (![arr isKindOfClass:NSArray.class] || arr.count == 0 || ![defName isKindOfClass:NSString.class])
                throw std::runtime_error("missing buckets in v4 manifest");
            full_buckets.resize(arr.count);
            for (NSUInteger i = 0; i < arr.count; ++i) {
                NSDictionary * bd = arr[i];
                if (![bd isKindOfClass:NSDictionary.class] || ![bd[@"name"] isKindOfClass:NSString.class] ||
                    ![bd[@"b"] isKindOfClass:NSNumber.class] || ![bd[@"s"] isKindOfClass:NSNumber.class] ||
                    ![bd[@"c"] isKindOfClass:NSNumber.class])
                    throw std::runtime_error("invalid v4 function");
                full_buckets[i].B = [bd[@"b"] intValue];
                full_buckets[i].S = [bd[@"s"] intValue];
                full_buckets[i].C = [bd[@"c"] intValue];
                const auto & fb = full_buckets[i];
                if (fb.B < 1 || fb.B > 4 || fb.S < 1 || fb.S > 512 || fb.C < 1 || fb.C > 256)
                    throw std::runtime_error("invalid v4 function dimensions");
                full_buckets[i].name = [bd[@"name"] UTF8String];
                if ([bd[@"name"] isEqual:defName]) default_full_bucket = (int)i;
            }
            if (default_full_bucket < 0) throw std::runtime_error("missing v4 default function");
            loadFullBucket(full_buckets[default_full_bucket]);
        } else if (is_fused) {
            std::vector<int> tile_list;
            if (is_multi) {
                NSArray * arr = m[@"tiles"];
                if (![arr isKindOfClass:NSArray.class] || arr.count == 0)
                    throw std::runtime_error("missing tiles array in v3 manifest");
                for (NSNumber * num in arr) tile_list.push_back(num.intValue);
            } else {
                tile_list.push_back(tile);
            }
            buckets.resize(tile_list.size());
            default_bucket = 0;
            for (size_t i = 0; i < tile_list.size(); ++i) {
                buckets[i].tile = tile_list[i];
                if (tile_list[i] == tile) default_bucket = (int)i;
            }
            loadBucket(buckets[default_bucket]);
            active_bucket = default_bucket;
            mod_bridge = [[MLMultiArray alloc] initWithShape:@[@1, @(dim * 6), @1, @1] dataType:MLMultiArrayDataTypeFloat16 error:&error];
            if (!mod_bridge) throw failure(@"Core ML mod_bridge", error);
            mod_tail = [[MLMultiArray alloc] initWithShape:@[@1, @(dim * 4), @1, @1] dataType:MLMultiArrayDataTypeFloat16 error:&error];
            if (!mod_tail) throw failure(@"Core ML mod_tail", error);
            x_tiles = [NSMutableArray array];
        } else {
            qkvg.reserve(num_layers);
            ffn.reserve(num_layers);
            for (int i = 0; i < num_layers; ++i) {
                @autoreleasepool {
                    qkvg.emplace_back(root, [NSString stringWithFormat:@"qkvg_%d", i], dim, dim * 4, tile, config);
                    ffn.emplace_back(root, [NSString stringWithFormat:@"ffn_%d", i], dim, dim, tile, config);
                }
            }
            input = [[MLMultiArray alloc] initWithShape:@[@1, @(dim), @1, @(tile)] dataType:MLMultiArrayDataTypeFloat16 error:&error];
            if (!input) throw failure(@"Core ML input", error);
            provider = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x": input} error:&error];
            if (!provider) throw failure(@"Core ML provider", error);
        }
        if (decoder_directory.empty()) {
            loadDecoder(model, root);
        } else {
            loadDistilledDecoder([NSURL fileURLWithPath:@(decoder_directory.c_str()) isDirectory:YES],
                                 mode_width ? mode_width : (pdd2 ? 384 : 0), mode_width != 0);
        }
        const std::string actualSha = shaFuture.get();
        if (![expectedSha isEqual:[NSString stringWithUTF8String:actualSha.c_str()]])
            throw std::runtime_error("Core ML manifest does not match GGUF");
    }

    void loadDistilledDecoder(NSURL * folder, int expected_width, bool require_int8 = false) {
        NSData * data = [NSData dataWithContentsOfURL:[folder URLByAppendingPathComponent:@"manifest.json"]];
        if (!data) throw std::runtime_error("missing " + std::string(folder.lastPathComponent.UTF8String) + "/manifest.json");
        NSDictionary * m = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        if (![m isKindOfClass:NSDictionary.class] || ![m[@"type"] isEqual:@"distilled_codec"] ||
            ![m[@"version"] isEqual:@1] || (![m[@"width"] isEqual:@384] && ![m[@"width"] isEqual:@768]) ||
            (expected_width && ![m[@"width"] isEqual:@(expected_width)]) ||
            (![m[@"weight_precision"] isEqual:@"fp16"] && ![m[@"weight_precision"] isEqual:@"int8"]) ||
            ![m[@"sample_rate"] isEqual:@24000] || ![m[@"hop"] isEqual:@960] ||
            ![m[@"halo"] isEqual:@8] || ![m[@"tile"] isKindOfClass:NSNumber.class] ||
            ![m[@"model"] isEqual:@"decoder.mlmodelc"] ||
            ![m[@"full_model"] isEqual:@"decoder_full.mlmodelc"])
            throw std::runtime_error("invalid distilled codec manifest");
        is_decoder_int8_weights = [m[@"weight_precision"] isEqual:@"int8"];
        if (require_int8 && !is_decoder_int8_weights) throw std::runtime_error("mode requires a W8A16 decoder");
        const int size = [m[@"tile"] intValue];
        if (size <= 16 || size > 128) throw std::runtime_error("invalid distilled codec tile");
        Graph graph(folder, @"decoder", 32, 1, size, config, 960);
        full_decoder = Graph(folder, @"decoder_full", 32, 1, size, config, 960);
        auto length = graph.model.modelDescription.inputDescriptionsByName[@"length"].multiArrayConstraint;
        if (!length || length.dataType != MLMultiArrayDataTypeInt32 || ![length.shape isEqual:@[@1]])
            throw std::runtime_error("invalid distilled codec length input");
        NSError * error = nil;
        decoder_length = [[MLMultiArray alloc] initWithShape:@[@1] dataType:MLMultiArrayDataTypeInt32 error:&error];
        if (!decoder_length) throw failure(@"decoder length", error);
        auto array = [[MLMultiArray alloc] initWithShape:@[@1, @32, @1, @(size)] dataType:MLMultiArrayDataTypeFloat16 error:&error];
        if (!array) throw failure(@"decoder input", error);
        auto source = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x": array, @"length": decoder_length} error:&error];
        if (!source) throw failure(@"decoder provider", error);
        decoder.push_back({size, 8, 960, 32, 1, graph, array, source});
    }

    void loadDecoder(const Gguf & model, NSURL * root) {
        if (const int steps = model.pdd_steps()) {
            int width = steps == 2 ? 384 : 768;
            NSString * name = steps == 2 ? @(mode_decoder(Mode::Standard)) : @"w768-24k.ane";
            return loadDistilledDecoder([root.URLByDeletingLastPathComponent URLByAppendingPathComponent:name isDirectory:YES], width, steps == 2);
        }
        NSURL * folder = [root.URLByDeletingLastPathComponent URLByAppendingPathComponent:@"codec.ane" isDirectory:YES];
        if (![NSFileManager.defaultManager fileExistsAtPath:folder.path]) return;
        NSData * manifest = [NSData dataWithContentsOfURL:[folder URLByAppendingPathComponent:@"manifest.json"]];
        if (!manifest) throw std::runtime_error("missing codec.ane/manifest.json");
        NSDictionary * codec = [NSJSONSerialization JSONObjectWithData:manifest options:0 error:nil];
        if (![codec isKindOfClass:NSDictionary.class] ||
            !([codec[@"version"] isEqual:@2] || [codec[@"version"] isEqual:@3] || [codec[@"version"] isEqual:@4]) ||
            ![codec[@"codec_sha256"] isEqual:@(model.str("irodori-tts.codec.sha256").c_str())] ||
            ![codec[@"stages"] isKindOfClass:NSArray.class] ||
            model.ints("irodori-tts.codec.decoder_rates") != std::vector<int64_t>{12, 10, 8, 2})
            throw std::runtime_error("Core ML codec manifest does not match GGUF");
        decoder_tail = [codec[@"version"] isEqual:@4] ? 2 : ([codec[@"version"] isEqual:@3] ? 1 : 0);
        is_decoder_int8_weights = [codec[@"weight_precision"] isEqual:@"int8"];
        const size_t nstages = decoder_tail > 0 ? 3 : 4;
        if ([codec[@"stages"] count] != nstages)
            throw std::runtime_error("Core ML codec stage count mismatch");
        decoder.resize(nstages);
        std::mutex errMutex;
        std::exception_ptr firstErr;
        auto * errMutexPtr = &errMutex;
        auto * firstErrPtr = &firstErr;
        const auto * modelPtr = &model;
        const int tailMode = decoder_tail;
        dispatch_apply(nstages, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
            @autoreleasepool {
                try {
                    NSDictionary * stage = codec[@"stages"][i];
                    const auto & shape = modelPtr->tensor("codec.dec.blk." + std::to_string(i) + ".up.weight").ne;
                    int ci, co, rate, halo;
                    if (tailMode == 2 && i == 2) {
                        ci = (int)shape.at(0);
                        co = 1;
                        rate = 16;
                        halo = 9;
                    } else if (tailMode == 1 && i == 2) {
                        ci = (int)shape.at(1);
                        co = 1;
                        rate = 2;
                        halo = 39 + (42 + 1 + 1) / 2;  // 61
                    } else {
                        ci = (int)shape.at(i == 2 ? 1 : 0);
                        co = i == 3 ? 1 : (int)shape.at(1);
                        rate = i == 2 ? 1 : (int)shape.at(2) / 2;
                        const int radius = i == 3 ? 42 : 39;
                        halo = (radius + rate / 2 + rate - 1) / rate;
                    }
                    if (rate <= 0 || ci <= 0 || ci % 4 || co <= 0 || (co != 1 && co % 4))
                        throw std::runtime_error("unexpected codec dimensions");
                    if (![stage isKindOfClass:NSDictionary.class] || ![stage[@"index"] isEqual:@(i)] ||
                        ![stage[@"channels_in"] isEqual:@(ci)] || ![stage[@"channels_out"] isEqual:@(co)] ||
                        ![stage[@"rate"] isEqual:@(rate)] || ![stage[@"halo"] isEqual:@(halo)] ||
                        ![stage[@"tile"] isKindOfClass:NSNumber.class])
                        throw std::runtime_error("invalid codec stage");
                    const int size = [stage[@"tile"] intValue];
                    if (size <= 2 * halo || size > 16384 / rate) throw std::runtime_error("invalid codec tile");
                    NSString * name = [NSString stringWithFormat:@"codec_%zu", i];
                    NSError * error = nil;
                    auto array = [[MLMultiArray alloc] initWithShape:@[@1, @(ci), @1, @(size)] dataType:MLMultiArrayDataTypeFloat16 error:&error];
                    if (!array) throw failure(@"codec input", error);
                    auto source = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x": array} error:&error];
                    if (!source) throw failure(@"codec provider", error);
                    decoder[i] = {size, halo, rate, ci, co,
                        Graph(folder, name, ci, co, size, config, rate), array, source};
                } catch (...) {
                    std::lock_guard<std::mutex> lk(*errMutexPtr);
                    if (!*firstErrPtr) *firstErrPtr = std::current_exception();
                }
            }
        });
        if (firstErr) std::rethrow_exception(firstErr);
    }

    void runWith(const Graph & graph, MLMultiArray * inArr, MLDictionaryFeatureProvider * inProv, int tsize,
                 const std::vector<float> & x, std::initializer_list<float *> parts) {
        if (x.empty() || x.size() % dim) throw std::invalid_argument("expected projection input [rows, dim]");
        const int rows = (int)(x.size() / dim);
        for (int offset = 0; offset < rows; offset += tsize) {
            @autoreleasepool {
                const int n = std::min(tsize, rows - offset);
                const float * src = x.data() + offset * dim;
                [inArr getMutableBytesWithHandler:^(void * bytes, NSInteger, NSArray<NSNumber *> * strides) {
                    auto dst = static_cast<__fp16 *>(bytes);
                    const int dc = strides[1].intValue, dr = strides[3].intValue;
                    pack_tile(src, dst, n, dim, tsize, dc, dr);
                }];
                NSError * error = nil;
                auto result = [graph.model predictionFromFeatures:inProv error:&error];
                MLMultiArray * output = [result featureValueForName:@"y"].multiArrayValue;
                if (!output) throw failure(graph.url.lastPathComponent, error);
                predictions++;
                [output getBytesWithHandler:^(const void * bytes, NSInteger) {
                    auto values = static_cast<const __fp16 *>(bytes);
                    const int dc = output.strides[1].intValue, dr = output.strides[3].intValue;
                    for (float * part : parts) {
                        unpack_tile(values, part + offset * dim, n, dim, dc, dr);
                        values += dim * dc;
                    }
                }];
            }
        }
    }

    void run(const Graph & graph, const std::vector<float> & x, std::initializer_list<float *> parts) {
        runWith(graph, input, provider, tile, x, parts);
    }
};

Ane::Ane(const Gguf & model, const std::string & directory, const std::string & decoder_directory, int mode_width) {
    @autoreleasepool { impl_ = std::make_unique<Impl>(model, directory, decoder_directory, mode_width); }
}
Ane::~Ane() = default;
uint64_t Ane::predictions() const { return impl_->predictions; }

int Ane::tile() const { return impl_->tile; }

std::string Ane::plan() const {
    int preferred = 0, total = 0;
    if (impl_->is_full) {
        const auto & fb = impl_->full_buckets.at(impl_->default_full_bucket);
        NSString * fn = [NSString stringWithUTF8String:fb.name.c_str()];
        @autoreleasepool { preferred += fb.graph.countANE(fb.cfg, total, fn); }
    } else if (impl_->is_fused) {
        const auto & b = impl_->buckets.at(impl_->default_bucket);
        NSString * fn = impl_->is_multi ? [NSString stringWithFormat:@"t%d", b.tile] : @"main";
        @autoreleasepool { preferred += b.qkvg0.countANE(b.cfg, total, fn); }
        for (const auto & graph : b.bridges) {
            @autoreleasepool { preferred += graph.countANE(b.cfg, total, fn); }
        }
        @autoreleasepool { preferred += b.tail_graph.countANE(b.cfg, total, fn); }
    } else {
        for (const auto * graphs : {&impl_->qkvg, &impl_->ffn}) {
            for (const auto & graph : *graphs) {
                @autoreleasepool { preferred += graph.countANE(impl_->config, total); }
            }
        }
    }
    for (const auto & d : impl_->decoder) preferred += d.graph.countANE(impl_->config, total);
    if (distilled()) preferred += impl_->full_decoder.countANE(impl_->config, total);
    if (total == 0) throw std::runtime_error("MLComputePlan reported no convolution operations");
    return "MLComputePlan conv preferred ANE " + std::to_string(preferred) + "/" + std::to_string(total);
}

bool Ane::fused() const { return impl_->is_fused; }
bool Ane::full_dit() const { return impl_->is_full; }
void Ane::preload_dit(int max_branches, const std::function<bool()> & should_cancel) {
    // Load the other branches of the default length first, then common article
    // lengths, leaving wide conditioning and long-form functions for last.
    for (int priority = 0; priority < 4; ++priority) {
        for (auto & fb : impl_->full_buckets) {
            const int rank = fb.C > 64 ? 3 : fb.S == impl_->tile ? 0 : fb.S > impl_->tile ? 1 : 2;
            if (rank != priority || fb.B > max_branches) continue;
            if (should_cancel()) return;
            impl_->loadFullBucket(fb);
        }
    }
}
bool Ane::int8_weights() const { return impl_->is_int8_weights; }
bool Ane::decoder_int8_weights() const { return impl_->is_decoder_int8_weights; }

bool Ane::full_step(const float * x_in, int64_t frames, int64_t latent_dim, int64_t nb, uint64_t generation,
                    const std::vector<std::vector<std::vector<FullCond>>> & conds,
                    const float * cos_t, const float * sin_t,
                    const std::vector<const float *> & mods,
                    std::vector<float> & v_out) {
    if (!impl_->is_full) return false;
    const int layers = impl_->num_layers, dim = impl_->dim, heads = impl_->heads, head_dim = dim / heads;
    // Compute max condition tokens across branches
    int64_t max_cond = 0;
    for (int64_t br = 0; br < nb; ++br) {
        int64_t tot = 0;
        for (const auto & c : conds[0][(size_t)br]) tot += c.tokens;
        max_cond = std::max(max_cond, tot);
    }
    // Plan how to partition nb branches into available B buckets (e.g. 3 -> 3 or 2 + 1).
    struct Chunk { int bucket_idx; int64_t br_start; int B; };
    std::vector<Chunk> plan_chunks;
    for (int64_t br = 0; br < nb;) {
        const int rem = (int)(nb - br);
        int bi = -1;
        int chosenB = 0;
        for (int tryB = std::min(rem, 4); tryB >= 1; --tryB) {
            bi = impl_->findFullBucket(tryB, frames, max_cond);
            if (bi >= 0) { chosenB = tryB; break; }
        }
        if (bi < 0) return false;
        plan_chunks.push_back({bi, br, chosenB});
        br += chosenB;
    }

    const int output_dim = impl_->output_dim;
    v_out.resize((size_t)(nb * frames * output_dim));
    const int half_dim = head_dim / 2;
    for (const auto & ch : plan_chunks) {
        auto & fb = impl_->full_buckets[ch.bucket_idx];
        impl_->loadFullBucket(fb);
        const int B = fb.B, S = fb.S, C = fb.C;
        const int64_t br0 = ch.br_start;

        // Build condition signature to skip repacking unchanged kc/vc/mask/cos/sin across steps
        std::vector<std::tuple<const float *, const float *, int64_t, float>> sig;
        sig.reserve((size_t)(layers * B * 3));
        for (int l = 0; l < layers; ++l) {
            for (int bi = 0; bi < B; ++bi) {
                for (const auto & seg : conds[l][(size_t)(br0 + bi)]) {
                    sig.emplace_back(seg.k, seg.v, seg.tokens, seg.scale);
                }
                sig.emplace_back(nullptr, nullptr, -1, 0.0f);  // branch delimiter
            }
        }
        const bool cond_same = (generation && fb.cached_generation == generation &&
                                fb.cached_frames == frames && fb.cached_cos == cos_t &&
                                fb.cached_sin == sin_t && fb.cached_conds == sig);

        @autoreleasepool {
            // Pack x: [1, latent_dim, 1, B * S]
            [fb.x_arr getMutableBytesWithHandler:^(void * bytes, NSInteger, NSArray<NSNumber *> * strides) {
                auto dst = static_cast<__fp16 *>(bytes);
                const int dc = strides[1].intValue, dr = strides[3].intValue;
                for (int d = 0; d < (int)latent_dim; ++d) {
                    __fp16 * row = dst + d * dc;
                    for (int bi = 0; bi < B; ++bi) {
                        const int base = bi * S;
                        for (int f = 0; f < (int)frames; ++f) {
                            row[(base + f) * dr] = static_cast<__fp16>(x_in[f * latent_dim + d]);
                        }
                        for (int f = (int)frames; f < S; ++f) {
                            row[(base + f) * dr] = 0;
                        }
                    }
                }
            }];

            // Pack mods: [1, layers * 6 * dim, 1, 1]
            const auto * modsPtr = &mods;
            [fb.mods_arr getMutableBytesWithHandler:^(void * bytes, NSInteger, NSArray<NSNumber *> * strides) {
                auto dst = static_cast<__fp16 *>(bytes);
                const int dc = strides[1].intValue;
                for (int l = 0; l < layers; ++l) {
                    const float * a_scl = (*modsPtr)[l * 6 + 0];
                    const float * a_shf = (*modsPtr)[l * 6 + 1];
                    const float * a_gt  = (*modsPtr)[l * 6 + 2];
                    const float * f_scl = (*modsPtr)[l * 6 + 3];
                    const float * f_shf = (*modsPtr)[l * 6 + 4];
                    const float * f_gt  = (*modsPtr)[l * 6 + 5];
                    const int base = l * 6 * dim;
                    for (int c = 0; c < dim; ++c) {
                        dst[(base + 0 * dim + c) * dc] = static_cast<__fp16>(a_scl[c] + 1.0f);
                        dst[(base + 1 * dim + c) * dc] = static_cast<__fp16>(a_shf[c]);
                        dst[(base + 2 * dim + c) * dc] = static_cast<__fp16>(a_gt[c]);
                        dst[(base + 3 * dim + c) * dc] = static_cast<__fp16>(f_scl[c] + 1.0f);
                        dst[(base + 4 * dim + c) * dc] = static_cast<__fp16>(f_shf[c]);
                        dst[(base + 5 * dim + c) * dc] = static_cast<__fp16>(f_gt[c]);
                    }
                }
            }];

            if (!cond_same) {
                const auto * condsPtr = &conds;
                // Pack kc & vc: [layers * B, heads, C, head_dim]
                auto pack_kv = [&](MLMultiArray * arr, bool is_v) {
                    [arr getMutableBytesWithHandler:^(void * bytes, NSInteger, NSArray<NSNumber *> * strides) {
                        auto dst = static_cast<__fp16 *>(bytes);
                        const int s0 = strides[0].intValue, s1 = strides[1].intValue;
                        const int s2 = strides[2].intValue, s3 = strides[3].intValue;
                        for (int l = 0; l < layers; ++l) {
                            for (int bi = 0; bi < B; ++bi) {
                                const int idx0 = (l * B + bi) * s0;
                                int tok = 0;
                                for (const auto & seg : (*condsPtr)[l][(size_t)(br0 + bi)]) {
                                    const float * src = is_v ? seg.v : seg.k;
                                    const float sc = seg.scale;
                                    for (int64_t t = 0; t < seg.tokens; ++t, ++tok) {
                                        const float * row = src + t * dim;
                                        for (int h = 0; h < heads; ++h) {
                                            __fp16 * d = dst + idx0 + h * s1 + tok * s2;
                                            const float * rh = row + h * head_dim;
                                            for (int k = 0; k < head_dim; ++k) d[k * s3] = static_cast<__fp16>(rh[k] * sc);
                                        }
                                    }
                                }
                                for (; tok < C; ++tok) {
                                    for (int h = 0; h < heads; ++h) {
                                        __fp16 * d = dst + idx0 + h * s1 + tok * s2;
                                        for (int k = 0; k < head_dim; ++k) d[k * s3] = 0;
                                    }
                                }
                            }
                        }
                    }];
                };
                pack_kv(fb.kc_arr, false);
                pack_kv(fb.vc_arr, true);

                // Pack mask: [B, 1, S, S + C]
                [fb.mask_arr getMutableBytesWithHandler:^(void * bytes, NSInteger, NSArray<NSNumber *> * strides) {
                    auto dst = static_cast<__fp16 *>(bytes);
                    const int s0 = strides[0].intValue, s2 = strides[2].intValue, s3 = strides[3].intValue;
                    const __fp16 zero = 0, neg = static_cast<__fp16>(-10000.0f);
                    for (int bi = 0; bi < B; ++bi) {
                        int64_t cb = 0;
                        for (const auto & seg : (*condsPtr)[0][(size_t)(br0 + bi)]) cb += seg.tokens;
                        std::vector<__fp16> row((size_t)(S + C), neg);
                        for (int k = 0; k < (int)frames; ++k) row[k] = zero;
                        for (int k = 0; k < (int)cb; ++k) row[S + k] = zero;
                        for (int q = 0; q < S; ++q) {
                            __fp16 * d = dst + bi * s0 + q * s2;
                            if (s3 == 1) std::memcpy(d, row.data(), (size_t)(S + C) * sizeof(__fp16));
                            else for (int k = 0; k < S + C; ++k) d[k * s3] = row[k];
                        }
                    }
                }];

                // Pack cos_t, sin_t: [1, 1, head_dim/2, 1, S]
                auto pack_rope = [&](MLMultiArray * arr, const float * src, __fp16 pad_val) {
                    [arr getMutableBytesWithHandler:^(void * bytes, NSInteger, NSArray<NSNumber *> * strides) {
                        auto dst = static_cast<__fp16 *>(bytes);
                        const int s2 = strides[2].intValue, s4 = strides[4].intValue;
                        for (int j = 0; j < half_dim; ++j) {
                            __fp16 * d = dst + j * s2;
                            for (int f = 0; f < (int)frames; ++f) d[f * s4] = static_cast<__fp16>(src[f * half_dim + j]);
                            for (int f = (int)frames; f < S; ++f) d[f * s4] = pad_val;
                        }
                    }];
                };
                pack_rope(fb.cos_arr, cos_t, static_cast<__fp16>(1.0f));
                pack_rope(fb.sin_arr, sin_t, static_cast<__fp16>(0.0f));

                fb.cached_generation = generation;
                fb.cached_frames = frames;
                fb.cached_cos = cos_t;
                fb.cached_sin = sin_t;
                fb.cached_conds = std::move(sig);
            }

            NSError * error = nil;
            auto result = [fb.graph.model predictionFromFeatures:fb.prov error:&error];
            MLMultiArray * v_arr = [result featureValueForName:@"v"].multiArrayValue;
            if (!v_arr) throw failure(fb.graph.url.lastPathComponent, error);
            impl_->predictions++;
            float * outBase = v_out.data() + (size_t)(br0 * frames * output_dim);
            [v_arr getBytesWithHandler:^(const void * bytes, NSInteger) {
                auto src = static_cast<const __fp16 *>(bytes);
                const int dc = v_arr.strides[1].intValue, dr = v_arr.strides[3].intValue;
                for (int bi = 0; bi < B; ++bi) {
                    float * dst_b = outBase + (size_t)(bi * frames * output_dim);
                    for (int f = 0; f < (int)frames; ++f) {
                        float * dst_f = dst_b + (size_t)(f * output_dim);
                        const int col = (bi * S + f) * dr;
                        for (int d = 0; d < (int)output_dim; ++d) dst_f[d] = static_cast<float>(src[d * dc + col]);
                    }
                }
            }];
        }
    }
    const double rows_all = (double)(nb * frames);
    count_macs(rows_all * (latent_dim + output_dim) * dim +
               (double)layers * rows_all * (5.0 * dim * dim + 3.0 * dim * impl_->hidden));
    return true;
}

void Ane::begin_step(const std::vector<float> & x, int rows) {
    impl_->step_rows = rows;
    const int bi = impl_->selectBucket(rows);
    impl_->active_bucket = bi;
    auto & b = impl_->buckets.at(bi);
    impl_->loadBucket(b);
    const int tsize = b.tile, dim = impl_->dim;
    const int ntiles = (rows + tsize - 1) / tsize;
    @autoreleasepool {
        [impl_->x_tiles removeAllObjects];
        NSError * error = nil;
        for (int t = 0; t < ntiles; ++t) {
            MLMultiArray * arr = [[MLMultiArray alloc] initWithShape:@[@1, @(dim), @1, @(tsize)]
                                                            dataType:MLMultiArrayDataTypeFloat16 error:&error];
            if (!arr) throw failure(@"Core ML x_tile", error);
            const int offset = t * tsize;
            const int n = std::min(tsize, rows - offset);
            const float * src = x.data() + (size_t)offset * dim;
            [arr getMutableBytesWithHandler:^(void * bytes, NSInteger, NSArray<NSNumber *> * strides) {
                pack_tile(src, static_cast<__fp16 *>(bytes), n, dim, tsize,
                          strides[1].intValue, strides[3].intValue);
            }];
            [impl_->x_tiles addObject:arr];
        }
    }
}

Qkvg Ane::bridge(int block, const std::vector<float> & y,
                 const float * attn_gate, const float * ffn_scale, const float * ffn_shift,
                 const float * ffn_gate, const float * next_scale, const float * next_shift) {
    auto & b = impl_->buckets.at(impl_->active_bucket);
    const int tsize = b.tile, dim = impl_->dim, rows = impl_->step_rows;
    const auto & graph = b.bridges.at(block);
    Qkvg out;
    for (auto * part : {&out.q, &out.k, &out.v, &out.gate}) part->resize((size_t)rows * dim);
    @autoreleasepool {
        [impl_->mod_bridge getMutableBytesWithHandler:^(void * bytes, NSInteger, NSArray<NSNumber *> * strides) {
            auto dst = static_cast<__fp16 *>(bytes);
            const int dc = strides[1].intValue;
            for (int c = 0; c < dim; ++c) {
                dst[(0 * dim + c) * dc] = static_cast<__fp16>(attn_gate[c]);
                dst[(1 * dim + c) * dc] = static_cast<__fp16>(ffn_scale[c] + 1.0f);
                dst[(2 * dim + c) * dc] = static_cast<__fp16>(ffn_shift[c]);
                dst[(3 * dim + c) * dc] = static_cast<__fp16>(ffn_gate[c]);
                dst[(4 * dim + c) * dc] = static_cast<__fp16>(next_scale[c] + 1.0f);
                dst[(5 * dim + c) * dc] = static_cast<__fp16>(next_shift[c]);
            }
        }];
        const int ntiles = (rows + tsize - 1) / tsize;
        for (int t = 0; t < ntiles; ++t) {
            @autoreleasepool {
                const int offset = t * tsize;
                const int n = std::min(tsize, rows - offset);
                const float * src = y.data() + (size_t)offset * dim;
                [b.y_input getMutableBytesWithHandler:^(void * bytes, NSInteger, NSArray<NSNumber *> * strides) {
                    pack_tile(src, static_cast<__fp16 *>(bytes), n, dim, tsize,
                              strides[1].intValue, strides[3].intValue);
                }];
                NSError * error = nil;
                auto feat = [[MLDictionaryFeatureProvider alloc]
                    initWithDictionary:@{@"x": impl_->x_tiles[t], @"y": b.y_input, @"mod": impl_->mod_bridge}
                                 error:&error];
                if (!feat) throw failure(@"Core ML bridge provider", error);
                auto result = [graph.model predictionFromFeatures:feat error:&error];
                MLMultiArray * x_out = [result featureValueForName:@"x_out"].multiArrayValue;
                MLMultiArray * qkvg_out = [result featureValueForName:@"qkvg"].multiArrayValue;
                if (!x_out || !qkvg_out) throw failure(graph.url.lastPathComponent, error);
                impl_->predictions++;
                impl_->x_tiles[t] = x_out;
                float * q_ptr = out.q.data() + (size_t)offset * dim;
                float * k_ptr = out.k.data() + (size_t)offset * dim;
                float * v_ptr = out.v.data() + (size_t)offset * dim;
                float * g_ptr = out.gate.data() + (size_t)offset * dim;
                [qkvg_out getBytesWithHandler:^(const void * bytes, NSInteger) {
                    auto values = static_cast<const __fp16 *>(bytes);
                    const int dc = qkvg_out.strides[1].intValue, dr = qkvg_out.strides[3].intValue;
                    for (float * part : {q_ptr, k_ptr, v_ptr, g_ptr}) {
                        unpack_tile(values, part, n, dim, dc, dr);
                        values += dim * dc;
                    }
                }];
            }
        }
    }
    count_macs((double)rows * dim * dim + 3.0 * rows * dim * impl_->hidden + 4.0 * rows * dim * dim);
    return out;
}

std::vector<float> Ane::tail(const std::vector<float> & y,
                             const float * attn_gate, const float * ffn_scale, const float * ffn_shift,
                             const float * ffn_gate, int latent_dim) {
    auto & b = impl_->buckets.at(impl_->active_bucket);
    const int tsize = b.tile, dim = impl_->dim, rows = impl_->step_rows;
    const auto & graph = b.tail_graph;
    std::vector<float> out((size_t)rows * latent_dim);
    @autoreleasepool {
        [impl_->mod_tail getMutableBytesWithHandler:^(void * bytes, NSInteger, NSArray<NSNumber *> * strides) {
            auto dst = static_cast<__fp16 *>(bytes);
            const int dc = strides[1].intValue;
            for (int c = 0; c < dim; ++c) {
                dst[(0 * dim + c) * dc] = static_cast<__fp16>(attn_gate[c]);
                dst[(1 * dim + c) * dc] = static_cast<__fp16>(ffn_scale[c] + 1.0f);
                dst[(2 * dim + c) * dc] = static_cast<__fp16>(ffn_shift[c]);
                dst[(3 * dim + c) * dc] = static_cast<__fp16>(ffn_gate[c]);
            }
        }];
        const int ntiles = (rows + tsize - 1) / tsize;
        for (int t = 0; t < ntiles; ++t) {
            @autoreleasepool {
                const int offset = t * tsize;
                const int n = std::min(tsize, rows - offset);
                const float * src = y.data() + (size_t)offset * dim;
                [b.y_input getMutableBytesWithHandler:^(void * bytes, NSInteger, NSArray<NSNumber *> * strides) {
                    pack_tile(src, static_cast<__fp16 *>(bytes), n, dim, tsize,
                              strides[1].intValue, strides[3].intValue);
                }];
                NSError * error = nil;
                auto feat = [[MLDictionaryFeatureProvider alloc]
                    initWithDictionary:@{@"x": impl_->x_tiles[t], @"y": b.y_input, @"mod": impl_->mod_tail}
                                 error:&error];
                if (!feat) throw failure(@"Core ML tail provider", error);
                auto result = [graph.model predictionFromFeatures:feat error:&error];
                MLMultiArray * v_out = [result featureValueForName:@"v"].multiArrayValue;
                if (!v_out) throw failure(graph.url.lastPathComponent, error);
                impl_->predictions++;
                float * out_ptr = out.data() + (size_t)offset * latent_dim;
                [v_out getBytesWithHandler:^(const void * bytes, NSInteger) {
                    auto values = static_cast<const __fp16 *>(bytes);
                    const int dc = v_out.strides[1].intValue, dr = v_out.strides[3].intValue;
                    unpack_tile(values, out_ptr, n, latent_dim, dc, dr);
                }];
            }
        }
        [impl_->x_tiles removeAllObjects];
    }
    count_macs((double)rows * dim * dim + 3.0 * rows * dim * impl_->hidden + (double)rows * dim * latent_dim);
    return out;
}

int64_t Ane::DecoderTile::start(int64_t written, int64_t rows) const {
    return written ? std::min(rows - size, written - halo) : 0;
}

int64_t Ane::DecoderTile::end(int64_t start, int64_t rows) const {
    return start + size == rows ? rows : start + size - halo;
}

Ane::DecoderTile Ane::decoder_tile(std::size_t index) const {
    if (impl_->decoder.empty() || index >= impl_->decoder.size()) return {};
    const auto & d = impl_->decoder.at(index);
    return {d.tile, d.halo};
}

bool Ane::distilled() const { return impl_->decoder_length != nil; }

int Ane::decoder_tail_mode() const { return impl_->decoder_tail; }

int64_t Ane::DecoderSlice::contiguous(int64_t count) const {
    if (!data || offset < 0 || offset >= width || count > width) throw std::out_of_range("invalid decoder slice");
    return std::min(count, width - offset);
}

namespace {
void copy_rows(const __fp16 * src, int64_t step, __fp16 * dst, int64_t stride, int64_t count) {
    if (step == 1 && stride == 1) {
        std::memcpy(dst, src, count * sizeof(__fp16));
    } else {
        for (int64_t i = 0; i < count; ++i) dst[i * stride] = src[i * step];
    }
}
}

void Ane::decode_tile(std::size_t index, DecoderInput x, int64_t skip, int64_t rows, DecoderOutput y, int valid_frames) {
    const auto & d = impl_->decoder.at(index);
    if (skip < 0 || rows < 0 || skip > d.tile || rows > d.tile - skip)
        throw std::out_of_range("invalid decoder tile interval");
    if (distilled()) {
        if (valid_frames < skip + rows || valid_frames > d.tile) throw std::out_of_range("invalid decoder length");
        impl_->decoder_length[0] = @(valid_frames);
    } else valid_frames = d.tile;
    const int inputs = d.inputs, outputs = d.outputs;
    @autoreleasepool {
        const int tile = d.tile;
        [d.input getMutableBytesWithHandler:^(void * bytes, NSInteger, NSArray<NSNumber *> * strides) {
            const int dc = strides[1].intValue, dr = strides[3].intValue;
            if (auto input = std::get_if<const float *>(&x)) {
                pack_tile(*input, static_cast<__fp16 *>(bytes), valid_frames, inputs, tile, dc, dr);
            } else {
                const auto slice = std::get<DecoderSlice>(x);
                const auto left = slice.contiguous(tile);
                for (int c = 0; c < inputs; c++) {
                    auto src = slice.data + c * slice.width;
                    auto dst = static_cast<__fp16 *>(bytes) + c * dc;
                    copy_rows(src + slice.offset, 1, dst, dr, left);
                    if (left < tile) copy_rows(src, 1, dst + left * dr, dr, tile - left);
                }
            }
        }];
        NSError * error = nil;
        const auto & graph = distilled() && valid_frames == tile ? impl_->full_decoder : d.graph;
        auto result = [graph.model predictionFromFeatures:d.provider error:&error];
        MLMultiArray * output = [result featureValueForName:@"y"].multiArrayValue;
        if (!output) throw failure(graph.url.lastPathComponent, error);
        impl_->predictions++;
        [output getBytesWithHandler:^(const void * bytes, NSInteger) {
            const int dc = output.strides[1].intValue, dr = output.strides[3].intValue;
            auto src = static_cast<const __fp16 *>(bytes) + skip * d.rate * dr;
            const int count = static_cast<int>(rows * d.rate);
            if (auto out = std::get_if<float *>(&y)) {
                if (outputs == 1) {
                    for (int j = 0; j < count; j++) (*out)[j] = src[j * dr];
                } else unpack_tile(src, *out, count, outputs, dc, dr);
            } else {
                const auto slice = std::get<DecoderSlice>(y);
                const auto left = slice.contiguous(count);
                for (int c = 0; c < outputs; c++) {
                    auto col = src + c * dc;
                    auto dst = slice.data + c * slice.width;
                    copy_rows(col, dr, dst + slice.offset, 1, left);
                    if (left < count) copy_rows(col + left * dr, dr, dst, 1, count - left);
                }
            }
        }];
    }
}

bool Ane::decode_stage(std::size_t index, const float * x, int64_t rows, int64_t channels_in, int64_t channels_out,
                       int64_t rate, float * y) {
    if (impl_->decoder.empty()) return false;
    const auto & d = impl_->decoder.at(index);
    if (d.inputs != channels_in || d.outputs != channels_out || rate != d.rate)
        throw std::runtime_error("invalid decoder stage");
    if (rows < d.tile) return false;
    const auto tile = decoder_tile(index);
    for (int64_t written = 0; written < rows;) {
        const auto start = tile.start(written, rows);
        const auto end = tile.end(start, rows);
        decode_tile(index, x + start * d.inputs, written - start, end - written, y + written * rate * d.outputs);
        written = end;
    }
    return true;
}

Qkvg Ane::qkvg(int block, const std::vector<float> & x) {
    Qkvg y;
    for (auto * part : {&y.q, &y.k, &y.v, &y.gate}) part->resize(x.size());
    if (impl_->is_fused) {
        auto & b = impl_->buckets.at(impl_->active_bucket);
        impl_->runWith(b.qkvg0, b.x0_input, b.x0_provider, b.tile, x, {y.q.data(), y.k.data(), y.v.data(), y.gate.data()});
    } else {
        impl_->run(impl_->qkvg.at(block), x, {y.q.data(), y.k.data(), y.v.data(), y.gate.data()});
    }
    count_macs(4.0 * x.size() * impl_->dim);
    return y;
}

std::vector<float> Ane::ffn(int block, const std::vector<float> & x) {
    std::vector<float> y(x.size());
    impl_->run(impl_->ffn.at(block), x, {y.data()});
    count_macs(3.0 * x.size() * impl_->hidden);
    return y;
}
}
