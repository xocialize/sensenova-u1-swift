// LiveU16Tests.swift — the SenseNova-U1.6 distill tiers through the package:
// T2I at the tier's default step count, an edit at tier defaults, and VQA.
// Gated behind SENSENOVA_LIVE_U16=1; SENSENOVA_ARTIFACTS is the directory that
// holds the `SenseNova-U1.6-8B-MoT-*` artifacts, SENSENOVA_U16_EDIT_SOURCE a
// 1024² PNG to edit and ask about, SENSENOVA_U16_OUT where the PNGs are written.
// SENSENOVA_U16_VARIANTS narrows the run (comma-separated raw values).

import Foundation
import MLXToolKit
import XCTest

@testable import MLXSenseNovaU1

final class LiveU16Tests: XCTestCase {

    func testU16TiersServeEverySurfaceAtTierDefaults() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["SENSENOVA_LIVE_U16"] == "1" else {
            throw XCTSkip("live U1.6 gates need SENSENOVA_LIVE_U16=1")
        }
        let sourceURL = URL(fileURLWithPath: try XCTUnwrap(env["SENSENOVA_U16_EDIT_SOURCE"]))
        let outDir = URL(fileURLWithPath: env["SENSENOVA_U16_OUT"] ?? NSTemporaryDirectory())
        let source = Image(format: .png, data: try Data(contentsOf: sourceURL), width: 1024, height: 1024)
        let wanted = env["SENSENOVA_U16_VARIANTS"]?.split(separator: ",").map(String.init)
        let variants = SenseNovaVariant.allCases.filter {
            $0.isU16 && (wanted?.contains($0.rawValue) ?? true)
        }
        XCTAssertFalse(variants.isEmpty)

        for variant in variants {
            let snapshot = LivePackageTests.artifactsRoot
                .appendingPathComponent(String(variant.repo.split(separator: "/").last!))
            let package = SenseNovaU1Package(
                configuration: .init(variant: variant, snapshotPath: snapshot.path))
            try await package.load()
            do {
                // steps and guidance omitted on purpose: the tier's defaults apply
                let t0 = Date()
                let t2i = try await package.run(
                    T2IRequest(
                        prompt: "A cinematic mountain lake at sunrise, realistic photography.",
                        width: 1024, height: 1024, seed: 42))
                let t2iSeconds = Date().timeIntervalSince(t0)
                let image = try XCTUnwrap(t2i as? T2IResponse).image
                XCTAssertGreaterThan(image.data.count, 10_000)
                try image.data.write(to: outDir.appendingPathComponent("\(variant.rawValue)__t2i.png"))

                let t1 = Date()
                let edited = try await package.run(
                    IEditRequest(
                        images: [source],
                        prompt: "Give him a red knitted scarf. Keep everything else the same.",
                        width: 1024, height: 1024, seed: 42))
                let editSeconds = Date().timeIntervalSince(t1)
                let edit = try XCTUnwrap(edited as? IEditResponse).image
                let size = LivePackageTests().decodePNGSize(edit.data)
                XCTAssertEqual(size?.0, 1024)
                try edit.data.write(to: outDir.appendingPathComponent("\(variant.rawValue)__edit.png"))

                let answer = try await package.run(
                    ImageAnalysisRequest(
                        image: source, prompt: "Describe this image in one sentence.",
                        metaData: ["maxTokens": .int(80)]))
                let text = try XCTUnwrap(answer as? ImageAnalysisResponse).text
                XCTAssertTrue(text.lowercased().contains("man"), "not grounded: \(text)")
                print(
                    "  [live-u16] \(variant.rawValue): default steps \(variant.defaultSteps), "
                        + "t2i \(String(format: "%.1f", t2iSeconds)) s, edit "
                        + "\(String(format: "%.1f", editSeconds)) s, vqa: \(text.prefix(140))")
            } catch {
                await package.unload()
                throw error
            }
            await package.unload()
        }
    }
}
