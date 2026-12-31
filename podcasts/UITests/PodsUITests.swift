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

    private func openProviderSettings() {
        // The optional listening tests push Connections below the lazy list's viewport.
        let link = app.buttons["provider-settings"].firstMatch
        if !link.exists || !link.isHittable { app.swipeUp() }
        tap("provider-settings")
    }

    private func settingsAdvanced() {
        tap("Settings")
        tap("advanced-settings")
    }

    private func openPlayerControls(checkStability:Bool = false) {
        tap("More options")
        if checkStability {
            // Leave the menu open across multiple filtered playback updates.
            let action = app.buttons["Advanced controls"].firstMatch
            XCTAssertTrue(action.waitForExistence(timeout:5))
            Thread.sleep(forTimeInterval:2)
        }
        tap("Advanced controls")
        XCTAssertTrue(app.staticTexts["episode-active"].waitForExistence(timeout:10))
    }

    private func waitForStatus(_ part:String,timeout:TimeInterval = 30, file:StaticString = #filePath, line:UInt = #line) {
        let status = app.staticTexts[part == "queued" ? "filter-status":"player-state"].firstMatch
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

    #if targetEnvironment(simulator)
    func testSpeechInspector() {
        continueAfterFailure = false
        app.launchArguments = ["-podUITest","-testSpeechInspector"]
        app.launch()
        let window = app.staticTexts["transcript-window"]
        XCTAssertTrue(window.waitForExistence(timeout:10))
        XCTAssertEqual(window.label,"Take the damn train")
        XCTAssertFalse(app.staticTexts["Still queued"].exists)
        tap("Previous speech window")
        XCTAssertEqual(window.label,"Take the train")
        tap("transcript-follow")
        XCTAssertEqual(window.label,"Take the damn train")
        // On iOS 26 the header's accessibility frame can include the entire
        // expanded card. Tap its visible title, away from the segmented control.
        let disclosure = app.buttons["lab-transcript"]
        let title = disclosure.staticTexts["Apple transcript"]
        XCTAssertTrue(title.waitForExistence(timeout:5))
        title.tap()
        XCTAssertTrue(app.buttons["speech-row-0"].waitForExistence(timeout:6))
        XCTAssertEqual(disclosure.value as? String,"Expanded")
        capture("SpeechAlerts")
        tap("Updates")
        tap("Next update")
        XCTAssertEqual(app.staticTexts["speech-update"].label,"Damn")
        tap("Next update")
        XCTAssertEqual(app.staticTexts["speech-update"].label,"Dan took the train.")
        tap("Previous update")
        XCTAssertEqual(app.staticTexts["speech-update"].label,"Damn")
        tap("Final")
        XCTAssertTrue(app.buttons["speech-row-0"].label.contains("Dan took the train."))
        title.tap()
        XCTAssertTrue(app.buttons["speech-row-0"].waitForNonExistence(timeout:3))
        XCTAssertEqual(disclosure.value as? String,"Collapsed")
        capture("SpeechCollapsed")
    }
    #endif

    private func assertSuggestedLookahead() {
        let expected = app.buttons["detector-Nemotron"].exists ? "lookahead-500" : "lookahead-2000"
        XCTAssertTrue(app.buttons[expected].isSelected)
        XCTAssertFalse(app.buttons["reset-lookahead"].exists)
    }

    func testListenerFirst() {
        launch()
        XCTAssertTrue(app.buttons["hero-play"].waitForExistence(timeout:42))
        XCTAssertTrue(app.buttons["topic-Comedy"].waitForExistence(timeout:6))
        for id in ["open-lab","detector-guide","real-mix","sound-check","lookahead-500"] {
            XCTAssertFalse(app.buttons[id].exists,id)
        }
        capture("Discover")
        tap("Settings")
        XCTAssertTrue(app.buttons["settings-Bleep"].waitForExistence(timeout:8))
        XCTAssertTrue(app.buttons["settings-Bleep"].isSelected)
        for id in ["open-lab","detector-guide","real-mix","sound-check"] {
            XCTAssertFalse(app.buttons[id].exists,id)
        }
        capture("ListenerSettings")
        tap("settings-Mute")
        XCTAssertTrue(app.buttons["settings-Mute"].isSelected)
        tap("advanced-settings")
        XCTAssertTrue(app.buttons["detector-guide"].waitForExistence(timeout:8))
        capture("Advanced")
        #if !CUTLINE_SAMPLE_TESTS
        for id in ["open-lab","sound-check"] { XCTAssertFalse(app.buttons[id].exists,id) }
        #endif
        tap("real-mix")
        waitForStatus("Now playing")
        XCTAssertTrue(app.buttons["episode-Mute"].isSelected)
        XCTAssertFalse(app.staticTexts["filter-status"].exists)
        XCTAssertFalse(app.buttons["start-preview"].exists)
        XCTAssertFalse(app.buttons["lookahead-500"].exists)
        capture("Listen")
        tap("transport")
        openPlayerControls()
        assertSuggestedLookahead()
        tap("hide-advanced")
        XCTAssertFalse(app.buttons["lookahead-500"].exists)
        XCTAssertEqual(app.buttons["transport"].label,"Play")
    }

    func testLiveFeaturedPlaybackAndResume() {
        launch()
        tap("hero-play",timeout:42)
        XCTAssertTrue(app.buttons["transport"].waitForExistence(timeout:70),"The featured show didn’t open in the player.")
        waitForStatus("Now playing",timeout:75)
        XCTAssertTrue(app.buttons["episode-Bleep"].isSelected)
        XCTAssertFalse(app.buttons["lookahead-500"].exists)
        capture("FeaturedPlayer")
        let elapsed = app.staticTexts["elapsed"].firstMatch
        let progressed = XCTNSPredicateExpectation(predicate:NSPredicate(format:"label > %@", "0:02"),object:elapsed)
        XCTAssertEqual(XCTWaiter.wait(for:[progressed],timeout:28),.completed)
        tap("transport")
        let before = elapsed.label
        tap("Minimize player")
        XCTAssertTrue(app.buttons["hero-resume"].waitForExistence(timeout:8))
        capture("FeaturedResume")
        tap("hero-resume")
        waitForStatus("Now playing")
        XCTAssertTrue(elapsed.label >= before)
        tap("transport")
        openPlayerControls()
        assertSuggestedLookahead()
        tap("lookahead-250")
        XCTAssertTrue(app.buttons["lookahead-250"].isSelected)
        tap("reset-lookahead")
        assertSuggestedLookahead()
        capture("SuggestedDelay")
        tap("hide-advanced")
        XCTAssertFalse(app.buttons["lookahead-500"].exists)
        XCTAssertEqual(app.buttons["transport"].label,"Play")
    }

    func testSampleOpensControlsWhilePlaying() {
        launch()
        settingsAdvanced()
        tap("real-mix")
        waitForStatus("Now playing")
        openPlayerControls(checkStability:true)
        waitForStatus("queued")
        XCTAssertEqual(app.buttons["transport"].label,"Pause")
        XCTAssertFalse(app.staticTexts["playback-error"].exists)
        tap("transport")
    }

    func testSampleStartsFiltered() {
        launch()
        tap("Settings")
        tap("settings-Original")
        tap("advanced-settings")
        tap("real-mix")
        waitForStatus("Now playing")
        XCTAssertTrue(app.buttons["episode-Bleep"].isSelected)
        XCTAssertFalse(app.buttons["return-episode"].exists)
        tap("episode-Mute")
        tap("transport")
        tap("Minimize player")
        tap("Settings")
        XCTAssertTrue(app.buttons["settings-Original"].isSelected)
    }

    func testSampleReturnsToEpisode() {
        launch()
        tap("hero-play",timeout:42)
        waitForStatus("Now playing",timeout:75)
        let elapsed = app.staticTexts["elapsed"].firstMatch
        let progressed = XCTNSPredicateExpectation(predicate:NSPredicate(format:"label > %@", "0:02"),object:elapsed)
        XCTAssertEqual(XCTWaiter.wait(for:[progressed],timeout:28),.completed)
        tap("transport")
        let paused = elapsed.label
        openPlayerControls()
        if !app.buttons["try-sample"].isHittable { app.swipeUp() }
        tap("try-sample")
        waitForStatus("Now playing")
        XCTAssertTrue(app.buttons["episode-Bleep"].isSelected)
        XCTAssertTrue(app.buttons["return-episode"].waitForExistence(timeout:5))
        capture("SampleFromEpisode")
        tap("episode-Original")
        waitForStatus("Now playing")
        tap("replay-sample")
        waitForStatus("Now playing")
        XCTAssertTrue(elapsed.label < "0:08")
        XCTAssertTrue(app.buttons["episode-Original"].isSelected)
        tap("return-episode")
        waitForStatus("Paused")
        XCTAssertTrue(app.buttons["episode-Bleep"].isSelected)
        XCTAssertEqual(elapsed.label,paused)
        XCTAssertFalse(app.buttons["replay-sample"].exists)
        tap("transport")
        waitForStatus("Now playing",timeout:60)
        tap("transport")
    }

    func testLargeTypeDiscover() {
        continueAfterFailure = false
        app.launchArguments = ["-podUITest","-AppleInterfaceStyle","Dark",
                               "-UIPreferredContentSizeCategoryName","UICTContentSizeCategoryAccessibilityM"]
        app.launch()
        XCTAssertTrue(app.buttons["hero-play"].waitForExistence(timeout:42))
        capture("LargeDiscover")
        tap("Settings")
        XCTAssertTrue(app.buttons["settings-Original"].waitForExistence(timeout:6))
        capture("LargeSettings")
        tap("settings-Original")
        XCTAssertTrue(app.buttons["settings-Original"].isSelected)
        tap("settings-Bleep")
        XCTAssertTrue(app.buttons["settings-Bleep"].isSelected)
    }

    func testBrowseTopics() {
        launch()
        tap("topic-Comedy",timeout:38)
        let field = app.textFields["search-text"]
        XCTAssertTrue(field.waitForExistence(timeout:8))
        XCTAssertEqual(field.value as? String,"Comedy")
        tap("Discover")
        tap("hero",timeout:40)
        XCTAssertTrue(app.buttons["follow"].waitForExistence(timeout:10))
    }

    #if CUTLINE_SAMPLE_TESTS
    func testDetectorLab() {
        launch()
        settingsAdvanced()
        XCTAssertTrue(app.buttons["open-lab"].waitForExistence(timeout:10))
        capture("LabEntry")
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
        XCTAssertTrue(app.buttons["Settings"].waitForExistence(timeout:8))
    }

    #endif

    func testFullEpisodeSwitches() throws {
        launch()
        settingsAdvanced()
        tap("real-mix")
        waitForStatus("Now playing")
        // Pause only while opening the system menu. Its idle waits can
        // otherwise consume most of this 51-second recording on a simulator.
        tap("transport")
        openPlayerControls()
        tap("transport")
        waitForStatus("queued")
        let elapsed = app.staticTexts["elapsed"].firstMatch
        let transport = app.buttons["transport"].firstMatch
        let applied = app.staticTexts["episode-active"].firstMatch
        let nemo = app.buttons["detector-Nemotron"].firstMatch
        let apple = app.buttons["detector-Apple Speech"].firstMatch
        let alternate = apple.exists ? apple : app.buttons["detector-MatchboxNet"].firstMatch
        XCTAssertTrue(transport.isHittable)
        assertSuggestedLookahead()
        XCTAssertTrue(applied.label.contains(nemo.exists ? "500 ms":"2 s"),applied.label)
        if nemo.exists {
            XCTAssertTrue(nemo.isSelected)
            XCTAssertTrue(applied.label.contains("Nemotron"),applied.label)
        } else {
            XCTAssertTrue(alternate.isSelected)
        }
        XCTAssertTrue(app.buttons["lookahead-100"].isHittable)
        capture("FullPlayer")
        tap("lookahead-250")
        waitForStatus("queued")
        XCTAssertTrue(applied.label.contains("250 ms"),applied.label)
        if nemo.exists {
            alternate.tap()
            waitForStatus("queued")
            XCTAssertTrue(alternate.isSelected)
            XCTAssertTrue(app.buttons["lookahead-2000"].isSelected)
            nemo.tap()
            XCTAssertTrue(app.buttons["lookahead-250"].isSelected)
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
        XCTAssertTrue(applied.label.contains(nemo.exists ? "2 s":"3 s"),applied.label)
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

    func testDetectorGuideSettings() {
        launch()
        settingsAdvanced()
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
        XCTAssertTrue(app.buttons["detector-guide"].waitForExistence(timeout:8))
    }

    func testDetectorGuideInPlayer() {
        launch()
        settingsAdvanced()
        tap("real-mix")
        waitForStatus("Now playing")
        tap("transport")
        openPlayerControls()
        tap("detector-guide")
        XCTAssertTrue(app.buttons["results-500"].waitForExistence(timeout:8))
        tap("Done")
        XCTAssertEqual(app.buttons["transport"].label,"Play")
    }

    func testRealMixAndPlaybackModes() {
        launch()
        settingsAdvanced()
        tap("real-mix")
        waitForStatus("Now playing")
        XCTAssertTrue(app.buttons["episode-Bleep"].isSelected)
        XCTAssertFalse(app.staticTexts["playback-error"].exists)
        capture("RealMix")
        tap("episode-Mute")
        waitForStatus("Now playing")
        XCTAssertTrue(app.buttons["episode-Mute"].isSelected)
        tap("transport")
        tap("Back 15 seconds")
        skipForward()
        let elapsed = app.staticTexts["elapsed"].firstMatch
        XCTAssertEqual(elapsed.label,"0:30")
        tap("transport")
        waitForStatus("Now playing")
        XCTAssertTrue(elapsed.label >= "0:30",elapsed.label)
        capture("PastThirty")
        tap("transport")
        XCTAssertEqual(app.buttons["transport"].label,"Play")
        tap("Back 15 seconds")
        XCTAssertTrue(elapsed.label < "0:30",elapsed.label)
        tap("episode-Original")
        XCTAssertTrue(app.buttons["episode-Original"].isSelected)
        XCTAssertEqual(app.buttons["transport"].label,"Play")
        tap("transport")
        XCTAssertTrue(app.buttons["episode-Original"].isSelected)
        tap("episode-Bleep")
        waitForStatus("Now playing")
        skipForward()
        waitForStatus("Finished",timeout:26)
        XCTAssertEqual(app.buttons["transport"].label,"Play")
        tap("transport")
        waitForStatus("Now playing")
        XCTAssertTrue(elapsed.label < "0:10",elapsed.label)
        tap("transport")
        tap("Minimize player")
    }

    #if CUTLINE_SAMPLE_TESTS
    func testFilterAndTransport() {
        launch(speech:true)
        tap("Library")
        tap("Saved")
        tap("play-row")
        XCTAssertTrue(app.buttons["transport"].waitForExistence(timeout:10))
        waitForStatus("Now playing")
        capture("EpisodePlayer")
        tap("transport")
        tap("Back 15 seconds")
        openPlayerControls()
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
        settingsAdvanced()
        tap("sound-check")
        XCTAssertTrue(app.buttons["preview-play"].waitForExistence(timeout:90))
        XCTAssertEqual(app.staticTexts["cut-count"].firstMatch.label,"5 marked sections")
        tap("Done")
        settingsAdvanced()
        openProviderSettings()
        XCTAssertTrue(app.secureTextFields.firstMatch.waitForExistence(timeout:5))
    }

    #endif

    func testSettingsAndConnections() {
        launch()
        tap("Settings")
        XCTAssertTrue(app.buttons["settings-Bleep"].waitForExistence(timeout:8))
        XCTAssertFalse(app.buttons["detector-guide"].exists)
        XCTAssertFalse(app.buttons["real-mix"].exists)
        capture("Settings")
        tap("advanced-settings")
        XCTAssertTrue(app.buttons["detector-guide"].waitForExistence(timeout:8))
        capture("SettingsAdvanced")
        openProviderSettings()
        XCTAssertTrue(app.secureTextFields.firstMatch.waitForExistence(timeout:6))
    }

    func testSearchConnectionShortcut() {
        launch()
        tap("Search")
        tap("YouTube")
        tap("Set up in-app search")
        XCTAssertTrue(app.secureTextFields.firstMatch.waitForExistence(timeout:8))
    }

    #if targetEnvironment(simulator)
    func testSpotifyShareSheet() {
        continueAfterFailure = false
        app.launchArguments = ["-podUITest","-testSpotifyShare"]
        app.launch()
        tap("Share episode")
        let cutline = app.descendants(matching:.any).matching(NSPredicate(format:"label == %@", "Cutline Pods")).firstMatch
        if !cutline.waitForExistence(timeout:4) {
            tap("More")
        }
        XCTAssertTrue(cutline.waitForExistence(timeout:6))
        cutline.tap()
        XCTAssertTrue(app.staticTexts["Saved to Cutline"].waitForExistence(timeout:10))
        capture("SavedToCutline")
        tap("Done")
        app.terminate()
        app.launchArguments = ["-podUITest","-testSpotifyImport"]
        app.launch()
        XCTAssertTrue(app.buttons["source-episode:7makk4oTQel546B0PZlDM5"].waitForExistence(timeout:12))
    }
    #endif

    func testSmartLinks() {
        app.launchArguments = ["-podUITest","-AppleInterfaceStyle","Dark"]
        app.launch()
        tap("Search")
        let field = app.textFields["search-text"]
        XCTAssertTrue(field.waitForExistence(timeout:8))
        field.tap()
        field.typeText("https://open.spotify.com/episode/7makk4oTQel546B0PZlDM5?si=123&utm_source=copy-link")
        let action = app.buttons["add-submit"]
        XCTAssertTrue(action.waitForExistence(timeout:6))
        XCTAssertEqual(action.label,"Open episode from Spotify")
        XCTAssertFalse(app.segmentedControls.firstMatch.exists)
        capture("SpotifyDetected")
        tap("Clear search")
        tap("Spotify")
        field.tap()
        field.typeText("youtu.be/UF8uR6Z6KLc")
        XCTAssertTrue(action.waitForExistence(timeout:6))
        XCTAssertEqual(action.label,"Open video from YouTube")
        tap("Clear search")
        XCTAssertTrue(app.buttons["Spotify"].isSelected)
        field.tap()
        field.typeText("https://feeds.npr.org/510289/podcast.xml")
        XCTAssertTrue(action.waitForExistence(timeout:6))
        XCTAssertEqual(action.label,"Follow RSS feed")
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
        XCTAssertFalse(app.buttons["add-submit"].exists)
        let error = app.staticTexts.matching(NSPredicate(format:"label CONTAINS %@", "Paste a Spotify show")).firstMatch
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
        tap("credits")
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
        app.navigationBars.buttons.firstMatch.tap()
        XCTAssertTrue(app.buttons["show-290783428"].firstMatch.waitForExistence(timeout:5))
        XCTAssertEqual(field.value as? String,"Planet Money")
        tap("show-290783428")
        XCTAssertTrue(app.buttons["play-latest"].waitForExistence(timeout:5))
        XCTAssertEqual(app.buttons["follow"].label,"Following")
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
        tap("Search")
        let field = app.textFields["search-text"]
        XCTAssertTrue(field.waitForExistence(timeout:8))
        field.tap()
        field.typeText("https://open.spotify.com/episode/7makk4oTQel546B0PZlDM5")
        let title = app.staticTexts["link-preview-title"]
        let loaded = XCTNSPredicateExpectation(predicate:NSPredicate(format:"exists == true AND label != %@", "Spotify episode"),object:title)
        XCTAssertEqual(XCTWaiter.wait(for:[loaded],timeout:20),.completed)
        capture("SpotifyPreview")
        tap("add-submit")
        XCTAssertFalse(app.descendants(matching:.any)["link-field"].firstMatch.exists)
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
