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

    Graph(NSURL * directory, NSString * name, int dim, int outputs, int tile, MLModelConfiguration * config) {
        url = [directory URLByAppendingPathComponent:[name stringByAppendingString:@".mlmodelc"]];
        NSError * error = nil;
        model = [MLModel modelWithContentsOfURL:url configuration:config error:&error];
        if (!model) throw failure(url.lastPathComponent, error);
        auto validate = [&](MLFeatureDescription * feature, int channels) {
            auto a = feature.multiArrayConstraint;
            if (a.dataType != MLMultiArrayDataTypeFloat16 || ![a.shape isEqual:@[@1, @(channels), @1, @(tile)]])
                throw std::runtime_error("unexpected Core ML signature for " + std::string(name.UTF8String));
        };
        validate(model.modelDescription.inputDescriptionsByName[@"x"], dim);
        validate(model.modelDescription.outputDescriptionsByName[@"y"], outputs);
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
    if (total == 0) throw std::runtime_error("MLComputePlan reported no convolution operations");
    return "MLComputePlan conv preferred ANE " + std::to_string(preferred) + "/" + std::to_string(total);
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
