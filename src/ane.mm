#import <CoreML/CoreML.h>
#include "ane.h"
#include "gguf.h"
#include "stages.h"
#include "layout.h"
#include <algorithm>
#include <stdexcept>

namespace irodori {
namespace {

std::runtime_error failure(NSString * context, NSError * error) {
    return std::runtime_error([[NSString stringWithFormat:@"%@ (%@)", context, error.localizedDescription] UTF8String]);
}

struct Graph {
    NSURL * url;
    MLModel * model;

    Graph(NSURL * directory, NSString * name, int dim, int outputs, int tile, MLModelConfiguration * config, int rate = 1) {
        url = [directory URLByAppendingPathComponent:[name stringByAppendingString:@".mlmodelc"]];
        NSError * error = nil;
        model = [MLModel modelWithContentsOfURL:url configuration:config error:&error];
        if (!model) throw failure(url.lastPathComponent, error);
        auto validate = [&](MLFeatureDescription * feature, int channels, int length) {
            auto a = feature.multiArrayConstraint;
            if (a.dataType != MLMultiArrayDataTypeFloat16 || ![a.shape isEqual:@[@1, @(channels), @1, @(length)]])
                throw std::runtime_error("unexpected Core ML signature for " + std::string(name.UTF8String));
        };
        validate(model.modelDescription.inputDescriptionsByName[@"x"], dim, tile);
        validate(model.modelDescription.outputDescriptionsByName[@"y"], outputs, tile * rate);
    }

    int countANE(MLModelConfiguration * config, int & total) const {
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
        for (MLModelStructureProgramOperation * op in plan.modelStructure.program.functions[@"main"].block.operations) {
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
    int tile, dim, hidden;
    uint64_t predictions = 0;
    MLModelConfiguration * config;
    MLMultiArray * input;
    MLDictionaryFeatureProvider * provider;
    std::vector<Graph> qkvg, ffn;

    struct Decoder {
        int tile, halo, rate, inputs, outputs;
        Graph graph;
        MLMultiArray * input;
        MLDictionaryFeatureProvider * provider;
    };
    std::vector<Decoder> decoder;

    Impl(const Gguf & model, const std::string & directory) {
        NSURL * root = [NSURL fileURLWithPath:[NSString stringWithUTF8String:directory.c_str()] isDirectory:YES];
        NSData * data = [NSData dataWithContentsOfURL:[root URLByAppendingPathComponent:@"manifest.json"]];
        if (!data) throw std::runtime_error("missing " + directory + "/manifest.json. Run tools/export.py on the GGUF or use --cpu.");
        NSDictionary * m = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        if (![m isKindOfClass:NSDictionary.class] || ![m[@"version"] isEqual:@1] ||
            ![m[@"dim"] isEqual:@(model.u64("irodori-tts.dit.dim"))] ||
            ![m[@"layers"] isEqual:@(model.u64("irodori-tts.dit.num_layers"))] ||
            ![m[@"flow"] isEqual:[NSString stringWithUTF8String:model.str("irodori-tts.flow").c_str()]] ||
            ![m[@"tile"] isKindOfClass:NSNumber.class] ||
            ![m[@"sha256"] isEqual:[NSString stringWithUTF8String:model.sha256().c_str()]])
            throw std::runtime_error("Core ML manifest does not match GGUF");
        tile = [m[@"tile"] intValue];
        dim = [m[@"dim"] intValue];
        hidden = (int)model.tensor("dit.blk.0.ffn_gate").ne.at(1);
        if (tile < 4 || tile > 2048 || dim != 1280) throw std::runtime_error("invalid projection dimensions");
        config = [MLModelConfiguration new];
        config.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        for (int i = 0; i < [m[@"layers"] intValue]; ++i) {
            @autoreleasepool {
                qkvg.emplace_back(root, [NSString stringWithFormat:@"qkvg_%d", i], dim, dim * 4, tile, config);
                ffn.emplace_back(root, [NSString stringWithFormat:@"ffn_%d", i], dim, dim, tile, config);
            }
        }
        NSError * error = nil;
        input = [[MLMultiArray alloc] initWithShape:@[@1, @(dim), @1, @(tile)] dataType:MLMultiArrayDataTypeFloat16 error:&error];
        if (!input) throw failure(@"Core ML input", error);
        provider = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x": input} error:&error];
        if (!provider) throw failure(@"Core ML provider", error);
        loadDecoder(model, root);
    }

    void loadDecoder(const Gguf & model, NSURL * root) {
        NSError * error = nil;
        NSURL * folder = [root.URLByDeletingLastPathComponent URLByAppendingPathComponent:@"codec.ane" isDirectory:YES];
        if (![NSFileManager.defaultManager fileExistsAtPath:folder.path]) return;
        NSData * manifest = [NSData dataWithContentsOfURL:[folder URLByAppendingPathComponent:@"manifest.json"]];
        if (!manifest) throw std::runtime_error("missing codec.ane/manifest.json");
        NSDictionary * codec = [NSJSONSerialization JSONObjectWithData:manifest options:0 error:nil];
        if (![codec isKindOfClass:NSDictionary.class] || ![codec[@"version"] isEqual:@2] ||
            ![codec[@"codec_sha256"] isEqual:@(model.str("irodori-tts.codec.sha256").c_str())] ||
            ![codec[@"stages"] isKindOfClass:NSArray.class] || [codec[@"stages"] count] != 4 ||
            model.ints("irodori-tts.codec.decoder_rates") != std::vector<int64_t>{12, 10, 8, 2})
            throw std::runtime_error("Core ML codec manifest does not match GGUF");
        for (int i = 0; i < 4; i++) {
            NSDictionary * stage = codec[@"stages"][i];
            const auto & shape = model.tensor("codec.dec.blk." + std::to_string(i) + ".up.weight").ne;
            const int ci = (int)shape.at(i == 2 ? 1 : 0), co = i == 3 ? 1 : (int)shape.at(1);
            const int rate = i == 2 ? 1 : (int)shape.at(2) / 2;
            if (rate <= 0 || ci <= 0 || ci % 4 || co <= 0 || (i != 3 && co % 4))
                throw std::runtime_error("unexpected codec dimensions");
            const int radius = i == 3 ? 42 : 39;
            const int halo = (radius + rate / 2 + rate - 1) / rate;
            if (![stage isKindOfClass:NSDictionary.class] || ![stage[@"index"] isEqual:@(i)] ||
                ![stage[@"channels_in"] isEqual:@(ci)] || ![stage[@"channels_out"] isEqual:@(co)] ||
                ![stage[@"rate"] isEqual:@(rate)] || ![stage[@"halo"] isEqual:@(halo)] ||
                ![stage[@"tile"] isKindOfClass:NSNumber.class])
                throw std::runtime_error("invalid codec stage");
            const int size = [stage[@"tile"] intValue];
            if (size <= 2 * halo || size > 8192 / rate) throw std::runtime_error("invalid codec tile");
            NSString * name = [NSString stringWithFormat:@"codec_%d", i];
            auto array = [[MLMultiArray alloc] initWithShape:@[@1, @(ci), @1, @(size)] dataType:MLMultiArrayDataTypeFloat16 error:&error];
            if (!array) throw failure(@"codec input", error);
            auto source = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x": array} error:&error];
            if (!source) throw failure(@"codec provider", error);
            decoder.push_back({size, halo, rate, ci, co,
                Graph(folder, name, ci, co, size, config, rate), array, source});
        }
    }

    void run(const Graph & graph, const std::vector<float> & x, std::initializer_list<float *> parts) {
        if (x.empty() || x.size() % dim) throw std::invalid_argument("expected projection input [rows, dim]");
        const int rows = (int)(x.size() / dim);
        for (int offset = 0; offset < rows; offset += tile) {
            @autoreleasepool {
                const int n = std::min(tile, rows - offset);
                const float * src = x.data() + offset * dim;
                [input getMutableBytesWithHandler:^(void * bytes, NSInteger, NSArray<NSNumber *> * strides) {
                    auto dst = static_cast<__fp16 *>(bytes);
                    const int dc = strides[1].intValue, dr = strides[3].intValue;
                    pack_tile(src, dst, n, dim, tile, dc, dr);
                }];
                NSError * error = nil;
                auto result = [graph.model predictionFromFeatures:provider error:&error];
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
};

Ane::Ane(const Gguf & model, const std::string & directory) {
    @autoreleasepool { impl_ = std::make_unique<Impl>(model, directory); }
}
Ane::~Ane() = default;
uint64_t Ane::predictions() const { return impl_->predictions; }

int Ane::tile() const { return impl_->tile; }

std::string Ane::plan() const {
    int preferred = 0, total = 0;
    for (const auto * graphs : {&impl_->qkvg, &impl_->ffn}) {
        for (const auto & graph : *graphs) {
            @autoreleasepool { preferred += graph.countANE(impl_->config, total); }
        }
    }
    for (const auto & d : impl_->decoder) preferred += d.graph.countANE(impl_->config, total);
    if (total == 0) throw std::runtime_error("MLComputePlan reported no convolution operations");
    return "MLComputePlan conv preferred ANE " + std::to_string(preferred) + "/" + std::to_string(total);
}

int64_t Ane::DecoderTile::start(int64_t written, int64_t rows) const {
    return written ? std::min(rows - size, written - halo) : 0;
}

int64_t Ane::DecoderTile::end(int64_t start, int64_t rows) const {
    return start + size == rows ? rows : start + size - halo;
}

Ane::DecoderTile Ane::decoder_tile(std::size_t index) const {
    if (impl_->decoder.empty()) return {};
    const auto & d = impl_->decoder.at(index);
    return {d.tile, d.halo};
}

void Ane::decode_tile(std::size_t index, const float * x, int64_t skip, int64_t rows, float * y) {
    const auto & d = impl_->decoder.at(index);
    if (skip < 0 || rows < 0 || skip > d.tile || rows > d.tile - skip)
        throw std::out_of_range("invalid decoder tile interval");
    const int inputs = d.inputs, outputs = d.outputs;
    @autoreleasepool {
        const int tile = d.tile;
        [d.input getMutableBytesWithHandler:^(void * bytes, NSInteger, NSArray<NSNumber *> * strides) {
            pack_tile(x, static_cast<__fp16 *>(bytes), tile, inputs, tile,
                      strides[1].intValue, strides[3].intValue);
        }];
        NSError * error = nil;
        auto result = [d.graph.model predictionFromFeatures:d.provider error:&error];
        MLMultiArray * output = [result featureValueForName:@"y"].multiArrayValue;
        if (!output) throw failure(d.graph.url.lastPathComponent, error);
        impl_->predictions++;
        [output getBytesWithHandler:^(const void * bytes, NSInteger) {
            const int dc = output.strides[1].intValue, dr = output.strides[3].intValue;
            auto src = static_cast<const __fp16 *>(bytes) + skip * d.rate * dr;
            const int count = static_cast<int>(rows * d.rate);
            if (outputs == 1) {
                for (int j = 0; j < count; j++) y[j] = src[j * dr];
            } else unpack_tile(src, y, count, outputs, dc, dr);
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
    impl_->run(impl_->qkvg.at(block), x, {y.q.data(), y.k.data(), y.v.data(), y.gate.data()});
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
