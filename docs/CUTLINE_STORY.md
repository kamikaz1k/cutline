# Why Cutline chose TinyASR for podcasts

One setting covered three more words. It also took more than four extra minutes out of a 19-minute recording.

When we let both detectors look three seconds ahead, Nemotron reached back three seconds from each alert. [Telegram TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) gave us word times instead. We could bleep the word and keep more of the sentence. That made **TinyASR at 3 seconds** our choice for the [Cutline Pods iPhone player](https://github.com/kamikaz1k/cutline/blob/master/podcasts/README.md#prepare-a-mac).

The story began with a much tighter deadline.

Imagine someone beginning an F-word. An /f/ on its own could just as easily be the start of “fine.” Would you mind hearing the /f/ if you heard nothing after it?

That question changed our 250 ms result from **10 to 387** successful mutes out of 938 podcast words. Same recordings. Same model. Same alerts. We had changed what we asked the player to protect.

Then we tried to teach a detector to take advantage of that extra time. Here’s what we learned about listening to real people, looking inside a recognizer and giving it four chances to act where it used to have one.

## The player gets the last word

We started with a small Zipformer keyword spotter, a queue of audio and a beep. Four out of six scripted targets fired. So did “dam.” On live speech the detector sometimes held onto weak evidence from a previous phrase for several seconds. Resetting after 350 ms of quiet cleared those stale guesses. It did little for the words we missed.

The player exposed the deeper problem. It takes a few milliseconds to run a model. It can take hundreds of milliseconds for a speaker to supply the evidence the model needs.

The median target in our podcast benchmark lasts 320 ms. Only 13 of 938 end within 100 ms. A player with 100 ms of added delay has to start making decisions about most words while someone is still saying them. It can keep as much past context as memory allows. Once it releases a sample to the speaker, it cannot call it back.

That distinction shaped the product. We built a podcast player where we controlled the audio and could switch detectors and lookahead. For downloaded episodes we could scan ahead. For the live experiment we fed each detector only the sound available at that instant.

## The synthetic demo flattered us

Our first trainable detector was a compact MatchboxNet model. At 500 ms it fully covered 87 of 142 targets from one speech generator. A more expressive generator gave us 9 of 72. Five real interviews gave us 15 of 172. On a separate set of calls it covered none of 16.

We changed the data. We retained 30,768 training clips from [NaturalVoices](https://huggingface.co/datasets/JHU-SmileLab/NaturalVoices_VC_870h), including ordinary speech and clean words that could fool the filter. We ran six training recipes on a Mac. On that podcast test, full mutes at 500 ms rose from 38 to 269 of 938 and clean cuts fell from 33 to 16. Those early tests had different control sets from the final study.

That was enough to keep going. It still left most of the words exposed.

## The transcript came too late

A large offline recognizer could find 916 of 951 target classes given the entire clip. But the streaming, four-bit [Nemotron](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) spelling signal took a median of 751 ms on matches. None of the 938 timed targets had that signal by 500 ms.

We read the signals inside the recognizer. A small classifier could use patterns in the sound before the decoder committed to the spelling. We let very strong evidence trigger a mute early, gave uncertain cases more time and kept the transcript as a backup. At 500 ms the staged detector signaled 736 targets by the deadline. The player covered 721 completely.

We tried to shrink it. A 5.52 MB student learned from the teacher and signaled only 361 targets by 500 ms. Keeping all the layers and reducing weight precision worked much better. Full coverage moved from 724 to 721. Across five audio collections the four-bit system processed 7.35 seconds of sound per second on the Mac, up from 5.58.

The phone experiment made the role of lookahead especially clear. On a 116-word montage drawn from our test set, at 500 ms a correct alert from Apple Speech fully covered four words, compared with 79 for Nemotron. At three seconds Apple covered 112 and Nemotron 107. Waiting is an excellent option when you already have the recording.

## What counts as an acceptable edit?

Allowing the first phoneme through gave us a precise, testable rule. A correct alert must hide **everything from the second sound through the end of the word**. The mute can start earlier. If a word lacks a usable phoneme boundary, it must be completely hidden. An unrelated beep cannot earn credit.

This rule explains the jump from 10 to 387 at 250 ms. It is still a proxy for listening. A vowel can give away more than a consonant. A listener can also fill in a blank from the sentence. We kept tracking fully audible misses, full mutes and accidental cuts alongside the new score.

## An early guess and a better ending

We tried [Earlybird](https://huggingface.co/sahilmahendrakar/Earlybird-29M). On an initial 385-word subset it beat the staged detector 32 to four at 100 ms, tied it within one word at 250 ms and trailed it by 34 at 500 ms. Each system had cases the other missed.

We trained classifiers with different deadlines, soft labels from Nemotron and varied alignment between speech and the input clock. We then updated the last two Earlybird layers. The small model took a median 2.37 ms per 80 ms input on the Mac. The larger four-bit detector took 9.48 ms.

It mattered how we ended the mute. A fixed expiry can expose the last syllable of a long word. We taught the model to estimate whether the target was still being spoken. With one fixed rule it passed 532 of 938 at 250 ms. Choosing rules per delay and extending the mute while the word remained active brought that to 551.

A second classifier on Modal took us to 586. It recovered at least part of 32 previously untouched words, then lost 32 others. The untouched count stayed at 299. A simpler second classifier that read speech features directly reached 589. These experiments used the original 20 ms editing grid.

## How often should the model get to act?

We tested which parts of Nemotron carried early evidence. With the same 8 ms processing allowance at 250 ms, a classifier reading layer 16 passed 605 words. One reading only the final layer passed 130. Their false alerts differed, so those numbers were clues about the architecture. They were never head-to-head wins under our limits.

We updated all 24 speech blocks. Against a frozen encoder, the primary 250 ms result went from 497 to 539. A second sensitivity setting reached 582 with fewer false alerts than the 589 reference. Then we discovered something a training run could easily get credit for by mistake. Placing the same cuts on a finer 10 ms grid brought 582 to **597**.

The next experiment changed a different clock. The first eight layers processed fresh speech every 20 ms using four staggered histories. The deeper layers updated every 80 ms. The classifier learned a separate adjustment for each of the four positions within that cycle. It combined the new evidence with the last available deeper context. No future audio was supplied.

We trained on one Modal H100 for 12 epochs. Five taught the new classifier. Seven updated the classifier and all 24 speech blocks together. Epoch eight won on development speech. By epoch twelve the training loss had almost halved again, but the primary development score at 250 ms had fallen from 526 to 418 of 764. The worker cost about $0.97 in compute. Sending the training inputs took longer than the worker ran.

## The result depended on the delay

Here are the locked settings on 10,610 test clips. We used 10 ms edit precision and kept 20 ms of playback safety. The reference was adaptive Earlybird at 100 ms, the previous tuned Nemotron at 250 ms and staged Nemotron at 500 ms. We counted false alerts separately on 10.36 hours of ordinary speech and 1.88 hours of clean soundalikes.

| Playback delay | On time out of 938 | Gained / lost | Ordinary alerts | Soundalike alerts |
| --- | ---: | ---: | ---: | ---: |
| 100 ms | 102 → 156 | 108 / 54 | 26 → 24 | 9 → 4 |
| 250 ms | 597 → 602 | 84 / 79 | 22 → 21 | 8 → 5 |
| 500 ms | 741 → 700 | 62 / 103 | 26 → 20 | 13 → 5 |

**100 ms.** Five targets illustrate why the faster clock helped. The first sound lasted 130 ms. The detector fired at 200 ms. Add 8 ms for processing and 20 ms for safety, subtract 100 ms of playback delay, then round up to the next 10 ms boundary. We could start the mute at 130 ms, exactly in time. Waiting for the next regular check at 260 ms would leave 50 ms exposed even with free computation.

Keeping the new detector and permitting only every fourth decision gave 106 timely mutes. Recalibrating the slower rule gave 105. The rapid rule’s 156 (16.6%) came with three more ordinary false alerts than the recalibrated version. It beat the historical best under the requested limits. More chances to act also create more chances to be wrong.

**250 ms.** The five-word lead concealed a change in the listening experience. Entire words muted rose from 230 to 312. We also removed 29 more seconds outside the marked words on those clips, and 1.26 more seconds of sound escaped after the first phoneme. Moving our automatic boundary estimates 40 ms later flipped the five-word lead into a four-word loss.

**500 ms.** The staged detector still earned its place. The new model left 222 words completely untouched compared with 101. Once there is time to confirm the word, giving up that confirmation gets expensive.

The original 20 ms editor gave the same order of results. The three comparisons were 94 → 142, 589 → 599 and 739 → 698. The lower starting point in the middle uses the direct second classifier, the best previous result under that editor.

## The same quarter second, eight ways

Here is the arc of the project at 250 ms. Hold the player fixed at the original 20 ms edit precision and let the first sound through. Each row uses the same 938 targets. Different experiments had different false-alert budgets, so read across each row before comparing it with the next.

| Detector | On time | Entire word hidden | Entire word audible | Ordinary / soundalike alerts |
| --- | ---: | ---: | ---: | ---: |
| Staged Nemotron with transcript backup | 387 | 10 | 181 | 26 / 13 |
| Earlybird with a fixed end | 532 | 83 | 299 | 34 / 16 |
| Earlybird with an adaptive end | 551 | 89 | 299 | 34 / 16 |
| Earlybird with a second classifier | 586 | 159 | 299 | 33 / 14 |
| Direct second classifier | 589 | 122 | 293 | 31 / 15 |
| Tuned Nemotron, primary setting | 539 | 184 | 268 | 14 / 8 |
| Tuned Nemotron, matched setting | 582 | 230 | 245 | 22 / 8 |
| Nemotron with 20 ms decisions | 599 | 312 | 238 | 21 / 5 |

The first row has the fewest completely audible words. The last row has the most completely hidden words. Both can be true because the first system often caught the **end** of a word. An edit that removes the last syllable can fail our timing test and still change what a listener understands.

Entire words hidden are a subset of on-time edits. We require the matching alert to do the work for both. To count entirely audible words we check every actual cut, including accidental ones.

## The clock in the data

We checked our assumptions by joining 236 test excerpts into 19 minutes of continuous audio. This was a subset of the same words, with the pauses and surrounding context changed. The new system updated 58,016 times including padding. Average service was 10.31 ms for every 20 ms of audio on a Mac. The 99th percentile including the processing queue was 32.2 ms. One backlog reached 820 ms.

Only 100 ms gave us a higher score while holding both false-alert counts down on this stream. We went from four to 14 of 116. At 250 ms, we went from 54 to 57 with one extra ordinary false alert. Direct, the other earlier classifier, had already scored 59 with coarser cuts. At 500 ms we fell from 83 to 73 with one extra soundalike alert.

We then noticed something unusually convenient about our data. Every annotated word started on an 80 ms boundary relative to its clip. The deep part of our model also ran every 80 ms.

We moved each recording by adding 20, 40 or 60 ms of silence and shifted its labels by exactly the same amount. We kept every sample of speech and reran the entire acoustic path on every recording with the settings locked. Here is what happened with 10 ms cuts.

| Delay | Original | +20 ms | +40 ms | +60 ms | Passed all four | Passed some |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 ms | 156 | 155 | 141 | 150 | 106 | 98 |
| 250 ms | 602 | 601 | 614 | 596 | 548 | 105 |
| 500 ms | 700 | 692 | 698 | 689 | 651 | 87 |

Each column describes the same 938 words. At 100 ms, 50 of the original 156 successes failed at least once when the start moved. Ordinary alerts changed from 24 to 19, 25 and 27. Soundalike alerts went from four to six, five and four.

**What if the old model was sensitive to timing too?** We returned to adaptive Earlybird at 100 ms, the one delay that had improved on both the clips and the joined audio. With the same changes to the recording, Earlybird passed 102, 108, 86 and 109 words. Only 21 words passed every time. The new model protected 106 every time.

The new detector gained 54, 47, 55 and 41 words at those four start times. Both kinds of false alert fell at the first three. At the last one, Earlybird made 22 ordinary and 11 soundalike errors. We made 27 and four. Five additional false alerts on ordinary speech broke our rule, even though the total fell.

This was an exploratory check. We kept the settings fixed. We reran 2,353 shifted clips with potential Earlybird alerts or near misses one at a time. The other quiet clips use batched scores, which can differ slightly. The historical 250 and 500 ms results apply only to the original alignment.

We could also move the recording for the new model’s recalibrated 80 ms control. At 100 ms the faster clock covered 51, 44, 30 and 41 additional words respectively. Each time, one or both kinds of false alert rose against that control. At 250 ms the lead ranged from a loss of four to a gain of 22. The extra opportunities clearly helped at the shortest delay. Their cost depends on what we compare them with.

We used 5,000 paired resamples of linked groups. The 95% intervals for changes in coverage were +2.44 to +9.08 percentage points at 100 ms, −1.69 to +3.99 at 250 ms and −8.49 to +0.51 at 500 ms. Just 34 groups supplied the marked words. Three supplied 573 of them. We have returned to this benchmark many times.

The ordinary false-alert intervals all allow increases on new material. Even on these clips, lower totals hide different mistakes. At 100 ms just one ordinary clip triggered both systems.

## Why the podcast result changed

A live microphone has to wait for the speaker. Our player already has access to the next part of an episode. We tried four English-capable TinyASR packs and picked a single 40.46 MB combination of the en-ru-uk model and Silero voice activity detector. The player checks overlapping sections on the phone’s CPU and adds a short margin around listed English words. We kept the original model weights.

We replayed the same 19-minute mix of podcast excerpts through the Swift player on a Mac. We scored the audio that would reach the listener. The opening sound could pass. A clean clip counted if even a small part of it disappeared.

| Podcast setting | Covered out of 116 | Clean clips hit out of 120 | Clean audio lost |
| --- | ---: | ---: | ---: |
| TinyASR at 3 s | 105 | 4 | 0.50 s |
| Nemotron at 500 ms | 89 | 9 | 3.42 s |
| Nemotron at 3 s | 108 | 37 | 42.96 s |

TinyASR hid 102 words completely and covered another three after the first sound. Compared with the old 500 ms default that meant 16 more timely edits and five fewer clean clips interrupted. Its cuts removed 99.40 seconds overall, including the words we wanted to hide. Nemotron removed 84.56 seconds at 500 ms and 356.04 seconds at 3 seconds.

On an iPhone 17 Pro we also ran the [Build 12 player](https://github.com/kamikaz1k/cutline/blob/master/docs/PODCAST_PLAYBACK.md) on a separate 51-second sample. TinyASR covered all eight words and touched none of the four clean excerpts. That confirms that the phone can run the filter. It leaves open how often a listener will notice a mistake on an unfamiliar show.

The live result held up. TinyASR exceeded our clean-speech limits at 100, 250 and 500 ms. Tuned Nemotron still leads our short tests at 100 and 250 ms and staged Nemotron leads at 500 ms.

## What we would do next

At 100 ms, 354 targets had no matching alert. Another 408 were already too late even with instantaneous computation at the same decision time. Only 17 first crossed the deadline because of processing. Three edits cut out too soon. Hardware alone has little room to rescue these decisions.

We would freeze these options and play unfamiliar, uninterrupted episodes through them. Give listeners the same passages in random order. Ask whether they could identify the target, whether a clean word vanished and which edit they preferred. Vary the start time independently of the speech. Keep a separate set of shows untouched for the next decision.

The best result in a table is only useful if it sounds better with the screen off.

---

## Project notebook

[Podcast playback](PODCAST_PLAYBACK.md) · [TinyASR experiments](TINYASR.md) · [First prototype](RESULTS.md) · [MatchboxNet](MATCHBOX_RESULTS.md) · [Podcast training](PODCAST_RESULTS.md) · [Recognizing and compressing](DETECTION_RESULTS.md) · [First phoneme](DETECTION_FIRST_SOUND.md) · [Phone comparison](../podcasts/Comparison.md) · [Stock Earlybird](EARLYBIRD.md) · [Adaptation](EARLYBIRD_LOCAL.md) · [Second classifier](EARLYBIRD_RECOVERY.md) · [Intermediate layers](EARLYBIRD_FEATURES.md) · [First Nemotron tune](NEMOTRON_FINETUNE.md) · [20 ms results](CADENCE20.md) · [All tables](CADENCE20_TABLES.md) · [Release recommendation](HUGGING_FACE.md)
