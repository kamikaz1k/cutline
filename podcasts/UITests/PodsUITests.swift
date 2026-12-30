import XCTest

@MainActor final class PodsUITests: XCTestCase {
    private let app = XCUIApplication()

    private func launch(speech:Bool = false) {
        continueAfterFailure = false
        app.launchArguments = ["-podUITest"] + (speech ? ["-includeSpeechFixture"]:[])
        app.launch()
    }

    private func tap(_ id:String,timeout:TimeInterval = 12,file:StaticString = #filePath,line:UInt = #line) {
        let button = app.buttons[id].firstMatch
        XCTAssertTrue(button.waitForExistence(timeout:timeout),"Button missing: \(id)",file:file,line:line)
        button.tap()
    }

    private func capture(_ name:String) {
        let attachment = XCTAttachment(screenshot:XCUIScreen.main.screenshot())
        attachment.name = name
        attachment.lifetime = .keepAlways
        add(attachment)
    }

    private func add(_ url:String) {
        tap("Add a link")
        let field = app.descendants(matching:.any)["link-field"].firstMatch
        XCTAssertTrue(field.waitForExistence(timeout:8))
        field.tap()
        field.typeText(url)
        tap("add-submit")
    }

    private func waitForStatus(_ part:String,timeout:TimeInterval = 30, file:StaticString = #filePath, line:UInt = #line) {
        let status = app.staticTexts["filter-status"].firstMatch
        let predicate = NSPredicate(format:"label CONTAINS %@",part)
        let expectation = XCTNSPredicateExpectation(predicate:predicate,object:status)
        let result = XCTWaiter.wait(for:[expectation],timeout:timeout)
        if result != .completed {
            capture("UnexpectedPlayerState")
            let error = app.staticTexts["playback-error"].firstMatch
            XCTFail(error.exists ? error.label:"Playback status did not show \(part)",file:file,line:line)
        }
    }

    // The mini player underneath the sheet also has a Forward button.
    // Scope the lookup to the player containing the transport controls.
    private func skipForward() {
        let player = app.scrollViews.containing(.button,identifier:"transport").firstMatch
        let forward = player.buttons["Forward 30 seconds"].firstMatch
        XCTAssertTrue(forward.waitForExistence(timeout:8))
        XCTAssertTrue(forward.isHittable)
        forward.tap()
    }

    func testDetectorLab() {
        launch()
        XCTAssertTrue(app.buttons["open-lab"].waitForExistence(timeout:10))
        capture("LabDiscover")
        tap("open-lab")
        XCTAssertTrue(app.buttons["lab-budget-500"].waitForExistence(timeout:20))
        XCTAssertTrue(app.buttons["lab-budget-500"].isSelected)
        XCTAssertTrue(app.buttons["lab-nemo"].isSelected)
        XCTAssertTrue(app.staticTexts["Mac replay"].exists)
        capture("LabHome")
        tap("lab-tuned")
        XCTAssertTrue(app.buttons["lab-tuned"].isSelected)
        XCTAssertFalse(app.buttons["lab-budget-3000"].isEnabled)
        tap("lab-budget-250")
        XCTAssertTrue(app.buttons["lab-tuned"].isSelected)
        tap("lab-budget-500")
        tap("lab-play")
        XCTAssertEqual(app.buttons["lab-play"].label,"Pause")
        tap("lab-apple")
        XCTAssertEqual(app.buttons["lab-play"].label,"Pause")
        XCTAssertTrue(app.buttons["lab-budget-500"].isSelected)
        XCTAssertTrue(app.buttons["lab-apple"].isSelected)
        tap("lab-play")
        for time in [100,250,500,3000] {
            tap("lab-budget-\(time)")
            XCTAssertTrue(app.buttons["lab-budget-\(time)"].isSelected)
            XCTAssertTrue(app.buttons["lab-apple"].isSelected)
        }
        tap("Mute")
        tap("Original")
        XCTAssertFalse(app.buttons["lab-nemo"].isSelected)
        XCTAssertFalse(app.buttons["lab-apple"].isSelected)
        tap("lab-nemo")
        tap("lab-next")
        XCTAssertTrue(app.buttons["lab-clips"].label.contains("2 of 236"))
        tap("lab-previous")
        tap("lab-budget-500")
        tap("lab-clips")
        tap("Different")
        capture("LabDifferent")
        tap("Close")
        tap("lab-source")
        tap("51-second podcast mix")
        XCTAssertTrue(app.buttons["lab-next"].waitForExistence(timeout:10))
        XCTAssertTrue(app.buttons["lab-source"].label.contains("Podcast mix"))
        tap("lab-next")
        tap("lab-tuned")
        XCTAssertTrue(app.buttons["lab-tuned"].isSelected)
        tap("lab-apple")
        capture("LabMix")
        tap("lab-replay")
        tap("lab-play")
        app.swipeUp()
        XCTAssertTrue(app.staticTexts["Fully covered"].waitForExistence(timeout:6))
        capture("LabScore")
        tap("How to read this")
        app.swipeUp()
        capture("LabInfo")
        tap("Done")
        XCTAssertTrue(app.buttons["open-lab"].waitForExistence(timeout:8))
    }

    func testFullEpisodeSwitches() throws {
        launch()
        tap("real-mix")
        waitForStatus("queued")
        let elapsed = app.staticTexts["elapsed"].firstMatch
        let transport = app.buttons["transport"].firstMatch
        let applied = app.staticTexts["episode-active"].firstMatch
        let nemo = app.buttons["detector-Nemotron"].firstMatch
        let apple = app.buttons["detector-Apple Speech"].firstMatch
        let alternate = apple.exists ? apple : app.buttons["detector-MatchboxNet"].firstMatch
        XCTAssertTrue(transport.isHittable)
        XCTAssertTrue(app.buttons["lookahead-2000"].isSelected)
        XCTAssertTrue(app.buttons["lookahead-100"].isHittable)
        capture("FullPlayer")
        tap("lookahead-250")
        waitForStatus("queued")
        XCTAssertTrue(applied.label.contains("250 ms"),applied.label)
        if nemo.exists {
            nemo.tap()
            waitForStatus("queued")
            XCTAssertTrue(applied.label.contains("Nemotron"),applied.label)
            XCTAssertEqual(transport.label,"Pause")
            capture("NemotronLive")
        }
        let before = elapsed.label
        tap("lookahead-500")
        waitForStatus("queued")
        XCTAssertTrue(applied.label.contains("500 ms"),applied.label)
        XCTAssertTrue(elapsed.label >= before,elapsed.label)
        tap("transport")
        let paused = elapsed.label
        for ms in [100,250,500,2000,3000] {
            let id = "lookahead-\(ms)"
            tap(id)
            XCTAssertTrue(app.buttons[id].isSelected)
            XCTAssertEqual(elapsed.label,paused)
            XCTAssertEqual(transport.label,"Play")
        }
        alternate.tap()
        XCTAssertTrue(alternate.isSelected)
        XCTAssertEqual(elapsed.label,paused)
        // Establish a deterministic paused seek. A slow simulator can spend
        // most of this 51 s clip driving the first few button taps.
        for _ in 0..<4 where elapsed.label != "0:00" { tap("Back 15 seconds") }
        XCTAssertEqual(elapsed.label,"0:00")
        skipForward()
        XCTAssertEqual(elapsed.label,"0:30")
        tap("transport")
        waitForStatus("queued")
        XCTAssertTrue(applied.label.contains("3 s"),applied.label)
        XCTAssertFalse(applied.label.contains("Nemotron"),applied.label)
        XCTAssertTrue(elapsed.label >= "0:30",elapsed.label)
        if nemo.exists {
            nemo.tap()
            waitForStatus("queued")
            XCTAssertTrue(applied.label.contains("Nemotron"))
            XCTAssertTrue(elapsed.label >= "0:30",elapsed.label)
            alternate.tap()
            waitForStatus("queued")
            XCTAssertFalse(applied.label.contains("Nemotron"),applied.label)
            XCTAssertTrue(elapsed.label >= "0:30",elapsed.label)
        }
        XCTAssertFalse(app.staticTexts["playback-error"].exists)
        tap("transport")
        tap("How lookahead works")
        capture("LookaheadHelp")
        tap("Got it")
    }

    func testDetectorGuide() {
        launch()
        tap("detector-guide")
        XCTAssertTrue(app.buttons["results-500"].waitForExistence(timeout:8))
        XCTAssertTrue(app.buttons["results-500"].isSelected)
        capture("DetectorGuide")
        tap("results-100")
        XCTAssertTrue(app.buttons["results-100"].isSelected)
        tap("results-250")
        XCTAssertTrue(app.buttons["results-250"].isSelected)
        app.swipeUp()
        capture("TunedResults")
        tap("Done")
        tap("real-mix")
        waitForStatus("queued")
        tap("transport")
        tap("detector-guide")
        XCTAssertTrue(app.buttons["results-500"].waitForExistence(timeout:8))
        tap("Done")
        XCTAssertEqual(app.buttons["transport"].label,"Play")
    }

    func testRealMixAndPlaybackModes() {
        launch()
        tap("real-mix")
        waitForStatus("queued")
        XCTAssertTrue(app.buttons["episode-Bleep"].isSelected)
        XCTAssertFalse(app.staticTexts["playback-error"].exists)
        capture("RealMix")
        tap("episode-Mute")
        waitForStatus("queued")
        XCTAssertTrue(app.buttons["episode-Mute"].isSelected)
        tap("transport")
        tap("Back 15 seconds")
        skipForward()
        let elapsed = app.staticTexts["elapsed"].firstMatch
        XCTAssertEqual(elapsed.label,"0:30")
        tap("transport")
        waitForStatus("queued")
        XCTAssertTrue(elapsed.label >= "0:30",elapsed.label)
        capture("PastThirty")
        tap("transport")
        XCTAssertEqual(app.buttons["transport"].label,"Play")
        tap("Back 15 seconds")
        XCTAssertTrue(elapsed.label < "0:30",elapsed.label)
        tap("episode-Original")
        waitForStatus("Original")
        XCTAssertEqual(app.buttons["transport"].label,"Play")
        tap("transport")
        XCTAssertTrue(app.buttons["episode-Original"].isSelected)
        tap("episode-Bleep")
        waitForStatus("queued")
        skipForward()
        waitForStatus("Finished",timeout:26)
        XCTAssertEqual(app.buttons["transport"].label,"Play")
        tap("transport")
        waitForStatus("queued")
        XCTAssertTrue(elapsed.label < "0:10",elapsed.label)
        tap("transport")
        tap("Minimize player")
    }

    func testFilterAndTransport() {
        launch(speech:true)
        tap("Library")
        tap("Saved")
        tap("play-row")
        XCTAssertTrue(app.buttons["transport"].waitForExistence(timeout:10))
        waitForStatus("queued")
        capture("EpisodePlayer")
        tap("transport")
        tap("Back 15 seconds")
        tap("start-preview")
        let count = app.staticTexts["cut-count"].firstMatch
        XCTAssertTrue(count.waitForExistence(timeout:90),"Could not prepare preview")
        XCTAssertEqual(count.label,"5 marked sections")
        capture("Filter")
        tap("Replay mark 1")
        tap("Original")
        tap("Mute")
        tap("250 ms")
        tap("100 ms")
        XCTAssertEqual(count.label,"No sections marked")
        tap("500 ms")
        // Five masks, four with full word coverage. The UI counts regions.
        XCTAssertEqual(count.label,"5 marked sections")
        tap("Ahead")
        tap("Bleep")
        XCTAssertEqual(count.label,"5 marked sections")
        tap("Done")
        tap("History")
        XCTAssertTrue(app.buttons["episode-detail"].firstMatch.waitForExistence(timeout:5))
        capture("History")
    }

    func testSoundCheck() {
        launch()
        tap("Settings")
        tap("sound-check")
        XCTAssertTrue(app.buttons["preview-play"].waitForExistence(timeout:90))
        XCTAssertEqual(app.staticTexts["cut-count"].firstMatch.label,"5 marked sections")
        tap("Done")
        tap("Settings")
        tap("YouTube & Spotify")
        XCTAssertTrue(app.secureTextFields.firstMatch.waitForExistence(timeout:5))
    }

    func testNoAccountAndInvalidLink() {
        launch()
        tap("Search")
        tap("YouTube")
        XCTAssertTrue(app.buttons["Paste a YouTube link"].waitForExistence(timeout:8))
        tap("Spotify")
        XCTAssertTrue(app.buttons["Paste a Spotify link"].waitForExistence(timeout:8))
        tap("Paste a Spotify link")
        let field = app.descendants(matching:.any)["link-field"].firstMatch
        XCTAssertTrue(field.waitForExistence(timeout:6))
        field.tap()
        field.typeText("https://open.spotify.com/track/invalid")
        tap("add-submit")
        let error = app.staticTexts.matching(NSPredicate(format:"label BEGINSWITH %@", "Paste an RSS feed")).firstMatch
        XCTAssertTrue(error.waitForExistence(timeout:8))
        tap("Cancel")
        tap("Library")
        tap("Saved")
        XCTAssertTrue(app.staticTexts["Listen later"].waitForExistence(timeout:5))
    }

    func testResearchCredits() {
        continueAfterFailure = false
        app.launchArguments = ["-podUITest","-AppleInterfaceStyle","Dark"]
        app.launch()
        tap("Settings")
        XCTAssertTrue(app.buttons["sound-check"].waitForExistence(timeout:12))
        let credits = app.buttons["Research credits & licenses"].firstMatch
        if !credits.exists || !credits.isHittable { app.swipeUp() }
        tap("Research credits & licenses")
        XCTAssertTrue(app.staticTexts.matching(NSPredicate(format:"label CONTAINS %@", "MSP-PODCAST_")).firstMatch.waitForExistence(timeout:8))
        let attribution = app.staticTexts.matching(NSPredicate(format:"label BEGINSWITH %@", "Cutline Pods is a local")).firstMatch
        if !attribution.exists { app.swipeUp() }
        XCTAssertTrue(attribution.waitForExistence(timeout:6))
        XCTAssertTrue(attribution.label.contains("CORAAL"))
        XCTAssertTrue(attribution.label.contains("NaturalVoices"))
    }

    func testLiveSearchAndFollow() {
        launch()
        XCTAssertTrue(app.buttons["hero"].waitForExistence(timeout:35))
        tap("Search")
        let field = app.textFields["search-text"]
        XCTAssertTrue(field.waitForExistence(timeout:6))
        field.tap()
        field.typeText("Planet Money\n")
        XCTAssertTrue(app.buttons["show-290783428"].firstMatch.waitForExistence(timeout:35))
        capture("Directory")
        tap("show-290783428")
        XCTAssertTrue(app.buttons["play-latest"].waitForExistence(timeout:45))
        tap("follow")
        XCTAssertEqual(app.buttons["follow"].label,"Following")
        capture("Show")
        tap("Save episode")
        tap("Library")
        XCTAssertTrue(app.staticTexts["New episodes"].waitForExistence(timeout:8))
        capture("Library")
        tap("Saved")
        tap("episode-detail")
        XCTAssertTrue(app.buttons["Remove from saved"].waitForExistence(timeout:8))
        tap("Done")
    }

    func testLiveAddFeedAndAppleLink() {
        launch()
        add("https://feeds.npr.org/510289/podcast.xml")
        XCTAssertTrue(app.buttons["play-latest"].waitForExistence(timeout:45))
        XCTAssertEqual(app.buttons["follow"].label,"Following")
        tap("Library")
        add("https://podcasts.apple.com/ca/podcast/planet-money/id290783428")
        XCTAssertTrue(app.buttons["play-latest"].waitForExistence(timeout:45))
        XCTAssertEqual(app.buttons["follow"].label,"Following")
        tap("follow")
        tap("Library")
        XCTAssertTrue(app.buttons["Find a show"].waitForExistence(timeout:8))
    }

    func testLiveSourceLinks() {
        launch()
        add("https://open.spotify.com/episode/7makk4oTQel546B0PZlDM5")
        XCTAssertTrue(app.buttons["Remove from saved"].waitForExistence(timeout:35))
        XCTAssertTrue(app.webViews.firstMatch.waitForExistence(timeout:14))
        XCTAssertTrue(app.progressIndicators["player-pending"].waitForNonExistence(timeout:20))
        XCTAssertTrue(app.webViews.firstMatch.descendants(matching:.button).firstMatch.waitForExistence(timeout:10))
        capture("Spotify")
        XCTAssertFalse(app.buttons["Reload player"].exists)
        tap("Done")
        XCTAssertTrue(app.buttons["source-episode:7makk4oTQel546B0PZlDM5"].waitForExistence(timeout:6))
        add("https://youtu.be/UF8uR6Z6KLc")
        XCTAssertTrue(app.buttons["Remove from saved"].waitForExistence(timeout:35))
        XCTAssertTrue(app.webViews.firstMatch.waitForExistence(timeout:14))
        XCTAssertTrue(app.progressIndicators["player-pending"].waitForNonExistence(timeout:20))
        XCTAssertTrue(app.webViews.firstMatch.descendants(matching:.button).firstMatch.waitForExistence(timeout:10))
        capture("YouTube")
        XCTAssertFalse(app.buttons["Reload player"].exists)
        tap("Done")
        XCTAssertTrue(app.buttons["source-video:UF8uR6Z6KLc"].waitForExistence(timeout:6))
    }
}
