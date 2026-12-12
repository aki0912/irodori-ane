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
}
