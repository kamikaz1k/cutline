#if DEBUG && targetEnvironment(simulator)
import SwiftUI

// The iOS simulator may not have English speech assets. Test presentation
// and revision navigation deterministically, without a recording or a model.
struct SpeechInspectorFixture:View {
    @State private var cursor = 0.0

    var body:some View {
        let hit = SpeechAlert(label:5,heard:1600,ready:1605,final:false)
        let trace = SpeechTrace(alerts:[hit],samples:48000,results:2,volatile:1,lastHeard:6000,
                                feedP99MS:0,feedMaxMS:0,elapsedMS:6010,prepareMS:0,updates:[
            SpeechUpdate(text:"Damn",startMS:1000,endMS:1400,heard:1600,received:1604,final:false,alerts:[hit]),
            SpeechUpdate(text:"Dan took the train.",startMS:1000,endMS:2600,heard:3000,received:3001,final:true,alerts:[])
        ])
        let word = LabWord(word:"damn",a:1000,b:1400,label:5,first:1100,agreement:nil)
        let clip = LabClip(clip:"test",kind:"target",a:0,b:3000,events:[word])
        let record = LabRecord(clips:[clip],samples:48000,pcmSha256:"test",nemotron:trace,apple:trace)
        let windows = [
            SpeechWindow(read:0..<1250,committed:750..<1000,text:"Take the train",matches:[],cuts:[]),
            SpeechWindow(read:0..<1500,committed:1000..<1250,text:"Take the damn train",
                         matches:[TimedWord(token:"damn",startMS:1000,endMS:1250)],cuts:[1000..<1250]),
            SpeechWindow(read:0..<1750,committed:1250..<1500,text:"Still queued",matches:[],cuts:[])
        ]
        ScrollView {
            PlayerSpeechWindows(windows:windows,position:1100,playing:true)
                .padding(16).background(Theme.dark,in:.rect(cornerRadius:21))
            AppleLabTranscript(trace:trace,window:0..<3000,score:LabResult(record,engine:.apple,budget:500),
                               cursor:{ cursor },seek:{ cursor = $0 })
        }.padding(18).page()
    }
}
#endif
