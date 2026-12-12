import Foundation
import IrodoriANE
import XCTest

final class EngineTests: XCTestCase {
    func testMissingModelThrows() {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        XCTAssertThrowsError(try IrodoriEngine(modelURL: root.appendingPathComponent("mf.gguf"),
                                               bundleURL: root.appendingPathComponent("mf.ane")))
    }

    func testSynthesis() throws {
        let root = URL(fileURLWithPath: "models", isDirectory: true)
        let model = root.appendingPathComponent("mf.gguf")
        let bundle = root.appendingPathComponent("mf.ane")
        try XCTSkipUnless(FileManager.default.fileExists(atPath: model.path), "Prepare the MF model first")
        let engine = try IrodoriEngine(modelURL: model, bundleURL: bundle)
        XCTAssertEqual(engine.sampleRate, 48_000)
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
