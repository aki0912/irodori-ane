import Foundation
import IrodoriANE
import XCTest

final class EngineTests: XCTestCase {
    func testMissingModelThrows() {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        XCTAssertThrowsError(try IrodoriEngine(modelURL: root.appendingPathComponent("mf.gguf"),
                                               bundleURL: root.appendingPathComponent("mf.ane")))
    }

    func testDirectoryModesRejectMissingAndRemoteDirectories() throws {
        let missing = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let remote = try XCTUnwrap(URL(string: "https://example.com/models"))
        for root in [missing, remote] {
            XCTAssertThrowsError(try IrodoriEngine(directoryURL: root))
            XCTAssertThrowsError(try IrodoriEngine(directoryURL: root, mode: .high))
        }
    }

    func testDirectoryModesMatchExplicitModels() throws {
        let root = URL(fileURLWithPath: "models", isDirectory: true)
        let profiles: [(IrodoriMode, String, String, Int)] = [
            (.standard, "pdd2", "w384-24k-w8a16.ane", 2),
            (.high, "mf", "w768-24k-w8a16.ane", 4),
        ]
        var tested = 0
        for (mode, model, decoder, steps) in profiles {
            let modelURL = root.appendingPathComponent("\(model).gguf")
            let bundleURL = root.appendingPathComponent("\(model).ane")
            let decoderURL = root.appendingPathComponent(decoder)
            try XCTSkipUnless([modelURL, bundleURL, decoderURL].allSatisfy {
                FileManager.default.fileExists(atPath: $0.path)
            }, "Prepare both mode models and W8A16 decoders first")
            let engine: IrodoriEngine
            if mode == .standard {
                engine = try IrodoriEngine(directoryURL: root)
            } else {
                engine = try IrodoriEngine(directoryURL: root, mode: mode)
            }
            let explicit = try IrodoriEngine(modelURL: modelURL, bundleURL: bundleURL, decoderURL: decoderURL)
            XCTAssertEqual(engine.sampleRate, 24_000)
            let text = "おはようございます。今日はいい天気ですね。"
            let pcm = try engine.synthesize(text: text, voiceURL: nil, caption: nil, instructions: nil, seed: 42)
            let expected = try explicit.synthesize(text: text, voiceURL: nil, caption: nil, instructions: nil, seed: 42)
            XCTAssertEqual(pcm, expected)
            XCTAssertEqual(pcm.count, 91 * 960 * MemoryLayout<Float>.size)
            var streamed = Data()
            try engine.stream(text: text, voiceURL: nil, caption: nil, instructions: nil, seed: 42,
                              steps: steps, shouldCancel: { false }) { streamed.append($0) }
            XCTAssertEqual(streamed, pcm)
            tested += 1
        }
        XCTAssertEqual(tested, 2)
    }

    func testVoiceCreationRejectsMissingModelAndRemoteURLs() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let model = root.appendingPathComponent("missing.gguf")
        let reference = root.appendingPathComponent("reference.wav")
        let destination = root.appendingPathComponent("saved.voice.gguf")
        let remote = try XCTUnwrap(URL(string: "https://example.com/audio.wav"))
        XCTAssertThrowsError(try IrodoriEngine.makeVoice(modelURL: model, referenceURL: reference,
                                                        destinationURL: destination))
        XCTAssertThrowsError(try IrodoriEngine.makeVoice(modelURL: remote, referenceURL: reference,
                                                        destinationURL: destination))
        XCTAssertThrowsError(try IrodoriEngine.makeVoice(modelURL: model, referenceURL: remote,
                                                        destinationURL: destination))
        XCTAssertThrowsError(try IrodoriEngine.makeVoice(modelURL: model, referenceURL: reference,
                                                        destinationURL: remote))
        XCTAssertFalse(FileManager.default.fileExists(atPath: destination.path))
    }

    func testDistilledSynthesis() throws {
        let root = URL(fileURLWithPath: "models", isDirectory: true)
        var tested = 0
        let fp16 = root.appendingPathComponent("w384-24k.ane")
        let profiles: [(Int, URL?)] = [(2, nil), (4, nil), (2, fp16)]
        for (steps, decoder) in profiles {
            let model = root.appendingPathComponent("pdd\(steps).gguf")
            guard FileManager.default.fileExists(atPath: model.path) else { continue }
            if let decoder, !FileManager.default.fileExists(atPath: decoder.path) { continue }
            let engine = try IrodoriEngine(modelURL: model, bundleURL: root.appendingPathComponent("pdd\(steps).ane"),
                                           decoderURL: decoder)
            XCTAssertEqual(engine.sampleRate, 24_000)
            let text = "おはようございます。今日はいい天気ですね。"
            let whole = try engine.synthesize(text: text, voiceURL: nil, caption: nil, instructions: nil, seed: 42)
            var pcm = Data()
            var chunks = 0
            try engine.stream(text: text, voiceURL: nil, caption: nil, instructions: nil, seed: 42,
                              steps: steps, shouldCancel: { false }) {
                chunks += 1
                pcm.append($0)
            }
            XCTAssertGreaterThan(chunks, 1)
            XCTAssertEqual(pcm, whole)
            XCTAssertThrowsError(try engine.stream(text: text, voiceURL: nil, caption: nil, instructions: nil,
                                                   seed: 42, steps: 3, shouldCancel: { false }) { _ in XCTFail() })
            tested += 1
        }
        try XCTSkipUnless(tested > 0, "Prepare a PDD model first")
    }

    func testMeanFlowDecoderSelection() throws {
        let root = URL(fileURLWithPath: "models", isDirectory: true)
        let model = root.appendingPathComponent("mf.gguf")
        let bundle = root.appendingPathComponent("mf.ane")
        try XCTSkipUnless(FileManager.default.fileExists(atPath: model.path), "Prepare the MF model first")
        var tested = 0
        for name in ["w384-24k", "w768-24k", "w384-24k-w8a16", "w768-24k-w8a16"] {
            let decoder = root.appendingPathComponent("\(name).ane")
            guard FileManager.default.fileExists(atPath: decoder.path) else { continue }
            let engine = try IrodoriEngine(modelURL: model, bundleURL: bundle, decoderURL: decoder)
            XCTAssertEqual(engine.sampleRate, 24_000)
            let text = "おはようございます。今日はいい天気ですね。"
            let whole = try engine.synthesize(text: text, voiceURL: nil, caption: nil, instructions: nil, seed: 42)
            XCTAssertEqual(whole.count, 91 * 960 * MemoryLayout<Float>.size)
            var streamed = Data()
            try engine.stream(text: text, voiceURL: nil, caption: nil, instructions: nil, seed: 42,
                              steps: 4, shouldCancel: { false }) { streamed.append($0) }
            XCTAssertEqual(streamed, whole)
            tested += 1
        }
        try XCTSkipUnless(tested > 0, "Prepare a 24 kHz decoder first")
    }

    func testSynthesis() throws {
        let root = URL(fileURLWithPath: "models", isDirectory: true)
        let model = root.appendingPathComponent("mf.gguf")
        let bundle = root.appendingPathComponent("mf.ane")
        try XCTSkipUnless(FileManager.default.fileExists(atPath: model.path), "Prepare the MF model first")
        let engine = try IrodoriEngine(modelURL: model, bundleURL: bundle)
        XCTAssertEqual(engine.sampleRate, 48_000)
        XCTAssertThrowsError(try engine.preload(maxBranches: 0, shouldCancel: { false }))
        XCTAssertThrowsError(try engine.preload(maxBranches: 5, shouldCancel: { false }))
        var checkpoints = 0
        try engine.preload(maxBranches: 1) {
            checkpoints += 1
            return true
        }
        // Older bundles have no separately loadable DiT functions.
        let manifest = try JSONSerialization.jsonObject(with: Data(contentsOf: bundle.appendingPathComponent("manifest.json"))) as? [String: Any]
        XCTAssertEqual(checkpoints, manifest?["version"] as? Int == 4 ? 1 : 0)
        XCTAssertThrowsError(try engine.synthesize(text: "", voiceURL: nil, caption: nil, instructions: nil, seed: 42))
        let pcm: Data = try engine.synthesize(text: "おはよう。", voiceURL: nil, caption: nil,
                                              instructions: nil, seed: 42)
        XCTAssertEqual(pcm.count % MemoryLayout<Float>.stride, 0)
        pcm.withUnsafeBytes { buffer in
            let samples = buffer.bindMemory(to: Float.self)
            XCTAssertGreaterThan(samples.count, 4800)
            XCTAssertTrue(samples.allSatisfy { $0.isFinite })
            XCTAssertTrue(samples.contains { abs($0) > 0.001 })
        }
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let reference = directory.appendingPathComponent("reference.wav")
        let voice = directory.appendingPathComponent("saved.voice.gguf")
        try referenceWAV(pcm, sampleRate: engine.sampleRate).write(to: reference)
        try IrodoriEngine.makeVoice(modelURL: model, referenceURL: reference, destinationURL: voice)
        let saved = try Data(contentsOf: voice)
        XCTAssertEqual(saved.prefix(4), Data("GGUF".utf8))
        let cloned = try engine.synthesize(text: "おはよう。", voiceURL: voice, caption: nil,
                                           instructions: nil, seed: 42)
        XCTAssertNotEqual(cloned, pcm)
        cloned.withUnsafeBytes { buffer in
            let samples = buffer.bindMemory(to: Float.self)
            XCTAssertGreaterThan(samples.count, 4800)
            XCTAssertTrue(samples.allSatisfy { $0.isFinite })
            XCTAssertTrue(samples.contains { abs($0) > 0.001 })
        }
        let malformed = directory.appendingPathComponent("invalid.wav")
        try Data("invalid audio".utf8).write(to: malformed)
        let failed = directory.appendingPathComponent("failed.voice.gguf")
        XCTAssertThrowsError(try IrodoriEngine.makeVoice(modelURL: model, referenceURL: malformed,
                                                        destinationURL: failed))
        XCTAssertFalse(FileManager.default.fileExists(atPath: failed.path))
        XCTAssertThrowsError(try IrodoriEngine.makeVoice(modelURL: model, referenceURL: reference,
                                                        destinationURL: voice))
        XCTAssertEqual(try Data(contentsOf: voice), saved)
        XCTAssertEqual(Set(try FileManager.default.contentsOfDirectory(atPath: directory.path)),
                       Set(["reference.wav", "saved.voice.gguf", "invalid.wav"]))

        func render() throws -> Data {
            try engine.synthesize(text: "おはよう。", voiceURL: voice, caption: nil,
                                  instructions: nil, seed: 42)
        }
        XCTAssertEqual(try render(), cloned)
        try FileManager.default.removeItem(at: voice)
        XCTAssertThrowsError(try render())
        let shifted = pcm.dropFirst(4096) + pcm.prefix(4096)
        try referenceWAV(shifted, sampleRate: engine.sampleRate).write(to: reference)
        try IrodoriEngine.makeVoice(modelURL: model, referenceURL: reference, destinationURL: voice)
        XCTAssertEqual(try Data(contentsOf: voice).count, saved.count)
        XCTAssertNotEqual(try render(), cloned)
        try saved.write(to: voice, options: .atomic)
        XCTAssertEqual(try render(), cloned)
    }

    func testVoiceCaptionAndStyleChangeIndependently() throws {
        let root = URL(fileURLWithPath: "models", isDirectory: true)
        let model = root.appendingPathComponent("v5.gguf")
        try XCTSkipUnless(FileManager.default.fileExists(atPath: model.path), "Prepare the v5 model first")
        let engine = try IrodoriEngine(modelURL: model, bundleURL: root.appendingPathComponent("v5.ane"))
        func render(_ caption: String?, _ style: String?) throws -> Data {
            try engine.synthesize(text: "明日の東京は晴れです。", voiceURL: nil, caption: caption,
                                  instructions: style, seed: 42)
        }
        let plain = try render(nil, nil)
        let captionOnly = try render("低い男性の声", nil)
        let styleOnly = try render(nil, "ゆっくり話す")
        let first = try render("低い男性の声", "ゆっくり話す")
        XCTAssertEqual(try render("低い男性の声", "ゆっくり話す"), first)
        XCTAssertEqual(try render(nil, "ゆっくり話す"), styleOnly)
        XCTAssertEqual(try render("低い男性の声", nil), captionOnly)
        XCTAssertNotEqual(try render("明るい女性の声", "ゆっくり話す"), first)
        XCTAssertNotEqual(try render("低い男性の声", "早口で話す"), first)
        XCTAssertEqual(try render(nil, nil), plain)
        XCTAssertEqual(try render("低い男性の声", "ゆっくり話す"), first)
    }

    func testStreamingStepsApplyOnlyToTheirRequest() throws {
        let root = URL(fileURLWithPath: "models", isDirectory: true)
        let model = root.appendingPathComponent("v5.gguf")
        try XCTSkipUnless(FileManager.default.fileExists(atPath: model.path), "Prepare the v5 model first")
        let engine = try IrodoriEngine(modelURL: model, bundleURL: root.appendingPathComponent("v5.ane"))
        let text = "[weary, breathy]<slow>はあ、</slow>今日はもう無理……。"
        func stream(steps: Int? = nil) throws -> Data {
            var pcm = Data()
            if let steps {
                try engine.stream(text: text, voiceURL: nil, caption: nil, instructions: nil, seed: 42,
                                  steps: steps, shouldCancel: { false }) { pcm.append($0) }
            } else {
                try engine.stream(text: text, voiceURL: nil, caption: nil, instructions: nil, seed: 42,
                                  shouldCancel: { false }) { pcm.append($0) }
            }
            return pcm
        }
        let original = try stream()
        XCTAssertEqual(try stream(steps: 40), original)
        XCTAssertEqual(try stream(steps: 0), original)
        let faster = try stream(steps: 20)
        XCTAssertNotEqual(faster, original)
        XCTAssertEqual(faster.count % MemoryLayout<Float>.stride, 0)
        faster.withUnsafeBytes { buffer in
            let samples = buffer.bindMemory(to: Float.self)
            XCTAssertGreaterThan(samples.count, 4800)
            XCTAssertTrue(samples.allSatisfy { $0.isFinite })
            XCTAssertTrue(samples.contains { abs($0) > 0.001 })
        }
        for invalid in [-1, Int.max] {
            XCTAssertThrowsError(try stream(steps: invalid)) {
                XCTAssertEqual(($0 as NSError).domain, "IrodoriANE")
            }
        }
        var checks = 0
        var blocks = 0
        XCTAssertThrowsError(try engine.stream(text: text, voiceURL: nil, caption: nil, instructions: nil,
                                                seed: 42, steps: 20, shouldCancel: {
            checks += 1
            return checks == 3
        }) { _ in blocks += 1 }) {
            XCTAssertEqual(($0 as NSError).domain, NSCocoaErrorDomain)
            XCTAssertEqual(($0 as NSError).code, NSUserCancelledError)
        }
        XCTAssertEqual(blocks, 0)
        XCTAssertEqual(try stream(), original)
        XCTAssertEqual(try engine.synthesize(text: text, voiceURL: nil, caption: nil,
                                              instructions: nil, seed: 42), original)
    }

    func testStreamingAndCancellation() throws {
        let root = URL(fileURLWithPath: "models", isDirectory: true)
        let model = root.appendingPathComponent("mf.gguf")
        try XCTSkipUnless(FileManager.default.fileExists(atPath: model.path), "Prepare the MF model first")
        let engine = try IrodoriEngine(modelURL: model, bundleURL: root.appendingPathComponent("mf.ane"))
        let text = "おはようございます。今日はいい天気ですね。"
        var blocks: [Data] = []
        func stream(_ cancel: () -> Bool) throws {
            try engine.stream(text: text, voiceURL: nil, caption: nil, instructions: nil, seed: 42,
                              shouldCancel: cancel) { block in
                XCTAssertFalse(block.isEmpty)
                XCTAssertEqual(block.count % MemoryLayout<Float>.stride, 0)
                blocks.append(block)
            }
        }
        func checkCancelled(_ error: Error) {
            XCTAssertEqual((error as NSError).domain, NSCocoaErrorDomain)
            XCTAssertEqual((error as NSError).code, NSUserCancelledError)
        }
        XCTAssertThrowsError(try stream { true }) { checkCancelled($0) }
        XCTAssertTrue(blocks.isEmpty)
        var checks = 0
        XCTAssertThrowsError(try stream {
            checks += 1
            return checks == 3
        }) { checkCancelled($0) }
        XCTAssertTrue(blocks.isEmpty)
        XCTAssertThrowsError(try stream { !blocks.isEmpty }) { checkCancelled($0) }
        XCTAssertEqual(blocks.count, 1)
        let first = blocks.first
        blocks.removeAll()
        var nested = false
        try stream {
            if !nested {
                nested = true
                do {
                    _ = try engine.synthesize(text: text, voiceURL: nil, caption: nil, instructions: nil, seed: 42)
                    XCTFail("recursive synthesis succeeded")
                } catch {
                    XCTAssertEqual((error as NSError).domain, "IrodoriANE")
                }
            }
            return false
        }
        XCTAssertTrue(nested)
        XCTAssertEqual(first, blocks.first)
        if FileManager.default.fileExists(atPath: root.appendingPathComponent("codec.ane").path) {
            XCTAssertGreaterThan(blocks.count, 1)
        }
        let whole = try engine.synthesize(text: text, voiceURL: nil, caption: nil, instructions: nil, seed: 42)
        XCTAssertEqual(Data(blocks.joined()), whole)
    }
}

private func referenceWAV(_ pcm: Data, sampleRate: Int) -> Data {
    var samples = Data()
    pcm.withUnsafeBytes { buffer in
        for sample in buffer.bindMemory(to: Float.self) {
            var value = Int16((max(-1, min(1, sample)) * 32767).rounded()).littleEndian
            withUnsafeBytes(of: &value) { samples.append(contentsOf: $0) }
        }
    }
    var wav = Data("RIFF".utf8)
    func append<T: FixedWidthInteger>(_ value: T) {
        var littleEndian = value.littleEndian
        withUnsafeBytes(of: &littleEndian) { wav.append(contentsOf: $0) }
    }
    append(UInt32(36 + samples.count))
    wav.append(contentsOf: "WAVEfmt ".utf8)
    append(UInt32(16))
    append(UInt16(1))
    append(UInt16(1))
    append(UInt32(sampleRate))
    append(UInt32(sampleRate * 2))
    append(UInt16(2))
    append(UInt16(16))
    wav.append(contentsOf: "data".utf8)
    append(UInt32(samples.count))
    wav.append(samples)
    return wav
}
