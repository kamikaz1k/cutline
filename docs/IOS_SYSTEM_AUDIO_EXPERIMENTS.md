# iOS system-audio experiment legs

Research snapshot: 2026-09-08. MediaDevice and ScreenCaptureKit behavior
described for iOS 27 is beta and must be confirmed on final hardware and OS
releases.

## Executive finding

The desired product is not merely an audio detector. It needs an audio
**interposer** with all four capabilities:

1. receive PCM from another app;
2. prevent the original PCM from becoming audible;
3. delay and transform the PCM;
4. render only the transformed stream to the selected output.

Current public APIs do not document a purely local virtual-output loopback on
iPhone. However, the new iOS 27 MediaDevice framework is a close match for a
**remote** output target: Apple says it can put third-party playback hardware in
the same route picker as AirPlay and Bluetooth and route real-time mixed system
audio through an extension to that device. Capturing a copy of system audio is
not sufficient: once the original samples have reached the speaker or
headphones, a later beep cannot undo them.

The product now has a hard no-external-hardware requirement. Under that
constraint, MediaDevice is rejected: its public contract is a remote playback
device, not a same-phone virtual device. ScreenCaptureKit is also not an
accepted product path because its sharing flow is too intrusive and it has not
demonstrated exclusive output replacement. Consequently, there is currently no
documented App Store API for a source-agnostic, system-wide, software-only audio
censor on iPhone. Leg A remains only as archived platform research unless Apple
adds a local virtual audio-device or system audio-effect capability.

Two categories are retained for decision history:

- **Leg A — source-agnostic realtime interposition:** closed for the current
  product constraints; retained as archived platform research.
- **Leg B — source-aware minimal latency:** preprocess known media or apply a
  precomputed censor timeline in a player or distribution path that cooperates.

## Relevant Apple platform boundaries

### MediaDevice on iOS 27: closest match to the registered-target idea

Apple's beta MediaDevice framework lets an extension discover a third-party
speaker, TV, or streaming device and publish it in the system media picker. The
framework overview says people can stream media from any iOS app to that
playback hardware. For real-time audio, the extension publishes an audio server
driver plug-in; the plug-in's I/O callbacks receive the mixed system audio and
the extension transmits it to the remote receiver.

This solves two problems ScreenCaptureKit does not:

- the route is selected as the actual destination, so the original stream is
  not simultaneously committed to the phone speaker; and
- the extension receives the route's mixed audio through an output-device
  callback rather than recording a copy of the display.

Important constraints:

- MediaDevice and AVSystemRouting require iOS 27 or later and are currently
  documented as beta.
- The container app and extension need the
  `com.apple.developer.media-device-extension` entitlement. The entitlement is
  constrained: the container app's sole purpose must be delivering and
  explaining the extension, and it cannot hold other managed entitlements.
- The documented design represents remote playback hardware discovered over a
  network, Wi-Fi, or Bluetooth. It does not promise a same-iPhone virtual
  receiver that loops back into the built-in speaker or an already-selected
  Bluetooth headset.
- Real-time sample support requires an audio server driver plug-in to appear
  promptly after route activation or the system rejects the connection.
- Apple says “any iOS app” at the framework level, while lower-level guidance
  also discusses media apps supporting the protocol. Spotify, YouTube, Apple
  Music, protected video, system sounds, and calls must each be verified.

The best product form is therefore a small real receiver—or the receiver built
into headphones, a speaker, or an adapter—plus a nearly UI-less iOS extension
that publishes it as “Censored Audio” in the normal route picker.

### ScreenCaptureKit on iOS 27: candidate capture path, not yet an interposer

Apple's beta iOS 27 documentation says ScreenCaptureKit can capture display and
audio content on iOS, return `CMSampleBuffer` objects, continue full-display
capture in the background, and use the system content-sharing picker. This is a
possible copy-based fallback, but it is not an accepted product experience and
MediaDevice is rejected because it requires a receiver.

Open questions that documentation does not resolve for this product:

- whether Spotify, YouTube, Apple Music, and protected video contribute audio;
- capture delivery latency relative to the samples already being rendered;
- whether the original audio can be suppressed while capture continues;
- whether our processed playback can coexist without being recaptured;
- whether a capture remains stable through app switches, locks, calls, and long
  sessions;
- final App Store and privacy behavior once iOS 27 is no longer beta.

Apple's sample is oriented around recording, mirroring, and clip export. It does
not demonstrate replacing the captured application's local playback.

### AVAudioSession: controls our session, not a documented per-app insert

`AVAudioSession` configures the behavior and route of the calling app's audio
session. It can mix with, duck, or interrupt other sessions. Ducking only
reduces other-app volume, Apple says not to use it for more than a few seconds,
and it does not provide their PCM. Activating a nonmixable playback session
interrupts the source rather than allowing it to keep producing audio for us.
`setOutputMuted` applies to the calling session; it is not documented as a way
to mute only Spotify while another app replays Spotify's samples.

### AUv3: useful DSP package, but only inside a cooperating host

An AUv3 effect can implement our ring buffer, detector, and replacement DSP.
However, the host app must discover and instantiate the extension. This is an
excellent controlled latency benchmark and a possible partner integration, but
Spotify, YouTube, and Apple Music do not automatically route through arbitrary
AUv3 effects.

### AudioDriverKit: not an iPhone virtual-device path

AudioDriverKit is available on macOS and M-series iPads, not iPhone. Apple's
documentation also says it supports physical audio devices and recommends a
different macOS-only mechanism for virtual devices. It is therefore not the
software-only iPhone codec/filter route.

### ReplayKit: legacy path is not the product answer

ReplayKit described screen and app-audio capture, but current APIs are marked
deprecated/no longer supported, Apple says it is incompatible with `AVPlayer`
content, and ScreenCaptureKit replaces it. It also exposed a broadcast copy,
not a documented system output replacement.

## Leg A — source-agnostic realtime interposition

### A1. Archived research — iOS 27 ScreenCaptureKit device spike

This would test the no-accessory capture/re-render idea, but it is no longer a
product candidate because the system sharing experience is too intrusive.

Prerequisites:

- full Xcode version supporting the iOS 27 SDK;
- an iPhone running the matching iOS 27 build;
- a second device or wired measurement interface for acoustic verification;
- subscriptions/accounts needed to exercise the selected target apps.

Build one small app with:

- `SCContentSharingPicker` full-display selection;
- `.audio` sample-buffer capture and timestamp logging;
- the `screen-capture` background execution mode;
- a passthrough delayed PCM queue before adding any ML;
- processed output using an audio session that excludes our own process from
  capture if the API honors that setting;
- a deterministic tone/chirp transformation so replacement is unmistakable;
- capture, render, and wall-clock timestamps in one report.

Test matrix:

| Test | Source | Required observation |
| --- | --- | --- |
| Reference | Our own tone/video app | Bit-identifiable PCM arrives in background |
| Apple baseline | Apple Podcasts or another unprotected player | Continuous app audio arrives |
| Spotify | Native Spotify app | PCM present; note protected/omitted intervals |
| YouTube | Native YouTube app | PCM present for video and ads separately |
| Apple Music | Native Music app | PCM present for subscription and local tracks |
| Protected video | One major subscription video app | Record whether audio is omitted |
| Replacement | Reference app | Original becomes inaudible; only delayed output remains |
| Feedback | Reference app | Re-rendered samples are not captured recursively |
| Lifecycle | Every passing source | App switch, lock, pause, seek, call interruption, 60 min |

Measure:

- capture callback interval and format;
- capture timestamp minus source presentation timestamp;
- capture-to-render latency;
- actual `ioBufferDuration` and `outputLatency` after session activation;
- missing, repeated, reordered, or zeroed frames;
- uncensored-original leakage level in dB;
- CPU, thermal state, battery rate, and detector real-time factor;
- whether the source is paused, ducked, or continues normally.

Pass gate — every condition is required:

1. target-app PCM is delivered continuously while our app is backgrounded;
2. the uncensored original can be made inaudible without stopping the source;
3. only our delayed stream reaches the output;
4. processed output does not feed back into capture;
5. the mechanism works for protected and unprotected target content;
6. the user interaction is an acceptable system capture-selection flow;
7. sustained operation is stable and faster than real time.

If condition 2 fails, ScreenCaptureKit is a monitor/recorder, not our codec.
Stop optimizing ML for this path. With hardware excluded, only source
cooperation remains.

### A2. Rejected — iOS 27 MediaDevice registered-output experiment

This was the closest low-intrusion universal route, but it is rejected for the
product because it requires a remote receiver. The design and experiment are
retained here in case the no-hardware constraint changes or Apple later permits
a local virtual receiver.

```text
Spotify / YouTube / any source app
        -> iOS system mix
        -> MediaDevice audio-server plug-in
        -> censor buffer + detector
        -> custom transport
        -> receiver output
```

User experience target:

1. install the extension's container app;
2. pair or discover the receiver once;
3. select “Censored Audio” from the normal AirPlay/Bluetooth-style picker;
4. continue using Spotify, YouTube, or another app normally.

Prototype the receiver first as software on a Mac or small Linux computer over
the local network. This avoids hardware design while proving system routing.
Only build a Bluetooth/USB product after the framework path passes.

Experiment gates:

1. request and obtain the Media Device Extension entitlement;
2. publish a dummy remote receiver in the system route picker;
3. publish the required audio server driver plug-in on activation;
4. confirm mixed PCM arrives from each target app with no original local output;
5. send PCM to the prototype receiver and play it continuously;
6. insert a deterministic delay and chirp replacement before adding ML;
7. measure route-selection time, driver callback cadence, transport buffering,
   output latency, dropouts, drift, CPU, thermal state, and one-hour stability;
8. repeat with protected and unprotected media, screen locked, and app switched.

Do not spend implementation time on a same-phone MediaDevice loopback. The
framework explicitly describes remote playback hardware, requires a
remote-streaming audio device, and provides no documented way to select the
virtual route and then forward back into the phone's built-in output or its
already-selected Bluetooth route.

### Why a virtual Bluetooth speaker app is not equivalent

Core Bluetooth lets an iOS app publish GATT services and characteristics. It
does not document an API for an app to register itself as a system A2DP audio
sink/source or turn an arbitrary GATT service into an audio route. Apple runs
profiles such as A2DP at the system level. AccessorySetupKit helps discover and
pair real Bluetooth/Wi-Fi accessories; it does not synthesize an audio device.

A physical Bluetooth receiver can appear exactly like headphones or a speaker.
It may then process audio and:

- play through its own speaker/headphones;
- feed a wired downstream output; or
- act as a second Bluetooth source to downstream headphones.

The last option adds a second Bluetooth codec and buffering hop, so it should
be compared against a wired or integrated-output baseline.

### A3. Controlled AUv3/host benchmark

Create an AUv3 effect and a tiny host app to measure the best-case software DSP
path when the source cooperates. It answers the latency question independently
from cross-app permissions.

Sweep:

- audio render buffers from the smallest honored value through the default;
- censor lookahead from 200–750 ms in 25 ms increments;
- CPU-only and Core ML execution policies;
- speech, dense music, and long thermal-load fixtures.

The AU render block performs no allocation, locking, file I/O, model loading, or
Objective-C/Swift runtime work. Detection runs off the render thread and writes
timestamped intervals to a lock-free queue.

### A4. Standard Bluetooth/USB accessory fallback

If software replacement fails, the clean source-agnostic architecture is a
physical audio endpoint:

```text
iPhone app audio -> selected wired/USB audio device
                 -> detector + delay + censor DSP
                 -> headphone/speaker output
```

The user intrusion is plugging in or selecting one output accessory. Unlike
screen capture, the accessory genuinely sits in the only audible path, so it
can guarantee that uncensored samples do not escape. A wired digital path is
the latency baseline. AirPlay is not: Apple documents that AirPlay output can
add about two seconds.

Product variants include a USB-C dongle, headphone adapter, headphones with the
model embedded, or a receiver/speaker. A Spotify Connect-style commercial
hardware integration is a partnership path, not a general consumer API.

## Leg B — source-aware minimal latency

This leg removes realtime recognition from the critical path wherever the
media identity or bytes are known before presentation.

### Common design

Produce a versioned interval sidecar:

```json
{
  "asset_id": "provider:stable-id",
  "audio_fingerprint": "...",
  "timeline_version": 1,
  "intervals": [
    {"start_ms": 12340, "end_ms": 12810, "target_id": "tier1-03"}
  ]
}
```

A cooperating player verifies the asset/fingerprint, follows seeks and playback
rate changes, and applies the intervals directly. This can make model latency
zero at playback time. Remaining latency is synchronization and render-buffer
latency.

### Integration options and intrusion

| Path | User concession | Native app coverage | Runtime added delay |
| --- | --- | --- | --- |
| Censored podcast RSS/feed proxy | Subscribe to an alternate feed | Podcast apps that accept the feed | Essentially zero |
| Our podcast/media player | Open/share media into our app | Sources whose bytes we may fetch/decode | Zero to one render buffer after preprocessing |
| Precomputed sidecar in partner player | Enable censor mode | Partner apps only | Near zero |
| AUv3 effect | Install and select the plug-in | AU-hosting apps only | Detector buffer unless sidecar is known |
| iOS 27 MediaDevice receiver | Rejected: requires a remote receiver | Potentially all media apps | Detector buffer plus receiver transport |
| iOS 27 capture/re-render | Rejected for product UX; research only | Unknown | Detector buffer if replacement works |
| External audio accessory | Rejected: hardware not allowed | All audible apps | Detector buffer plus transport |

### Provider reality

- **Open podcasts/RSS:** best first target. We can preprocess whole episodes,
  publish censored media or an interval sidecar, and avoid an inference delay
  during listening. Rights, hosting, and feed-update behavior still need review.
- **Spotify native app:** Spotify's iOS SDK remotely controls the Spotify app;
  it does not document a PCM processing hook. Its developer policy explicitly
  says Spotify content must remain in its original form. A commercial product
  therefore needs universal system/hardware interposition or a direct Spotify
  agreement.
- **YouTube native/embedded player:** the IFrame API offers play, pause, seek,
  and volume controls, not raw PCM. YouTube's developer policies prohibit API
  clients from separating or modifying audio/video components. Treat direct
  audio replacement as a partnership question, not an ordinary API build.
- **Apple Music:** MusicKit and MediaPlayer expose player/queue control. No
  documented third-party raw-PCM effect insertion was found. With MediaDevice,
  hardware, and ScreenCaptureKit excluded, this requires cooperation from Apple
  or a media path we control.
- **Protected subscription video:** assume neither capture nor transformation
  until proven on-device and contractually permitted. Record each provider as a
  separate result rather than generalizing from an unprotected test file.

## Latency model

For realtime interposition with no source lookahead:

```text
required_added_delay = capture_delivery_delay
                     + onset_to_detection_decision
                     + detection_queue_jitter
                     + censor_pre_roll
                     + render_safety
```

The platform/render contribution should be tens of milliseconds on a direct
route, not hundreds: Apple documents a roughly 20 ms default I/O buffer and a
5 ms low-latency preference example, while emphasizing that preferences are
not guarantees and the actual value must be queried after activation. The
dominant intrinsic term is acoustic evidence from target onset to a
high-confidence decision.

Engineering hypotheses to test, not promises:

| Milestone | Added delay target |
| --- | ---: |
| First high-recall custom model | 500–750 ms |
| Tuned causal framewise model | 350–550 ms |
| Aggressive research target | 250–350 ms |
| Below 200 ms | Unlikely at high precision for complete-word censorship |

For precomputed source-aware intervals, `onset_to_detection_decision` is zero
at playback time. The practical floor becomes timestamp synchronization plus
one or two render buffers, provided the player itself applies the censor.

## Recommended execution order

1. Close A2 MediaDevice and A4 accessory work while the no-hardware requirement
   holds. Do not request the managed entitlement or build a receiver.
2. Treat A1 ScreenCaptureKit as archived research, not a product path, because
   its user-consent flow is unacceptable and exclusive replacement is unproven.
3. Run A3 AUv3 only to benchmark the detector inside a cooperating audio graph;
   it cannot cover Spotify, YouTube, or Apple Music automatically.
4. Put implementation effort into Leg B: podcast feed preprocessing, our own
   player, or censor-timeline integration with a cooperating provider/player.
5. For each desired third-party app, seek an explicit integration or platform
   partnership that supplies decoded PCM or accepts a censor timeline.
6. If universal coverage of unmodified third-party apps remains mandatory,
   record the product as platform-blocked on iPhone until Apple exposes a local
   virtual output device or system-wide audio-effect API.

## Primary sources

- Apple MediaDevice overview, routing guide, extension guide, and entitlement:
  https://developer.apple.com/documentation/MediaDevice
  https://developer.apple.com/documentation/avsystemrouting/routing-and-streaming-media-to-remote-devices
  https://developer.apple.com/documentation/MediaDevice/creating-a-media-device-extension
  https://developer.apple.com/documentation/bundleresources/entitlements/com.apple.developer.media-device-extension
- Apple managed capability requests:
  https://developer.apple.com/help/account/capabilities/capability-requests/
- Apple Core Bluetooth, AccessorySetupKit, and Bluetooth accessory programs:
  https://developer.apple.com/documentation/corebluetooth/cbperipheralmanager
  https://developer.apple.com/documentation/AccessorySetupKit
  https://developer.apple.com/bluetooth/
- Apple ScreenCaptureKit overview and iOS 27 sample:
  https://developer.apple.com/documentation/screencapturekit and
  https://developer.apple.com/documentation/screencapturekit/capturing-screen-content-on-ios
- Apple Audio Unit v3 plug-ins:
  https://developer.apple.com/documentation/audiotoolbox/audio-unit-v3-plug-ins
- Apple AudioDriverKit and physical-device limitation:
  https://developer.apple.com/documentation/audiodriverkit and
  https://developer.apple.com/documentation/audiodriverkit/creating-an-audio-device-driver
- Apple AVAudioSession and I/O buffer guidance:
  https://developer.apple.com/documentation/avfaudio/avaudiosession and
  https://developer.apple.com/library/archive/documentation/Audio/Conceptual/AudioSessionProgrammingGuide/OptimizingForDeviceHardware/OptimizingForDeviceHardware.html
- Spotify iOS SDK and policy notes:
  https://developer.spotify.com/documentation/ios and
  https://developer.spotify.com/documentation/ios/getting-started
- YouTube IFrame API and developer policies:
  https://developers.google.com/youtube/iframe_api_reference and
  https://developers.google.com/youtube/terms/developer-policies
