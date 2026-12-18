package th.dicelab.research

import kotlin.math.*

enum class SignalGrade { GOOD, FAIR, POOR, UNAVAILABLE }

data class NoiseSnapshot(
    val calibrated: Boolean=false, val calibrating: Boolean=false, val progress: Double=0.0,
    val floor: Double=0.0, val spreadDb: Double=0.0, val liveRms: Double=0.0,
    val driftDb: Double=0.0, val grade: SignalGrade=SignalGrade.UNAVAILABLE, val failure: String?=null
)

/** Background is measured only during an explicit calibration. Suppression supplies filtered spectral features. */
class NoiseProfile {
    private var start=0L
    private var active=false
    private var floor=0.0
    private var spread=0.0
    private var live=0.0
    private var idle=0.0
    private var frames=0
    private val rmsSamples=ArrayList<Double>()
    private var power=DoubleArray(0)
    private var bins=0
    private var failure: String?=null
    private val duration=8_000_000_000L
    @Synchronized fun begin(now: Long) {
        start=now; active=true; floor=0.0; spread=0.0; frames=0
        rmsSamples.clear(); power=DoubleArray(0); bins=0; idle=0.0; failure=null
    }
    @Synchronized fun observe(now: Long,rms: Double,mag: DoubleArray,idleAllowed: Boolean): FloatArray {
        live=rms
        if(active) {
            if(power.size!=mag.size) { power=DoubleArray(mag.size); bins=0 }
            if(rmsSamples.size<2000) rmsSamples.add(rms)
            for(i in mag.indices) power[i]+=mag[i]*mag[i]
            bins++; frames++
            if(now-start>=duration) {
                active=false
                if(frames>=50) {
                    val sorted=rmsSamples.sorted()
                    val median=sorted[sorted.size/2]
                    if(median<1e-6) {
                        failure="NO_SIGNAL"; floor=0.0; power=DoubleArray(0)
                        return FloatArray(mag.size) { mag[it].toFloat() }
                    }
                    floor=median
                    val lo=sorted[(sorted.size*.1).toInt()]
                    val hi=sorted[(sorted.size*.9).toInt()]
                    spread=20*log10((hi+1e-9)/(lo+1e-9))
                    for(i in power.indices) power[i]/=bins.coerceAtLeast(1)
                    idle=floor
                } else { floor=0.0; power=DoubleArray(0); failure="INSUFFICIENT_FRAMES" }
            }
        } else if(idleAllowed && floor>0) idle=if(idle==0.0) rms else .98*idle+.02*rms
        // A bounded Wiener-like gain and gentle low-frequency attenuation.
        // Raw and filtered spectra remain available for comparison.
        val ready=!active && floor>0 && power.size==mag.size
        return FloatArray(mag.size) { i ->
            val gain=if(ready) sqrt((1-power[i]/(mag[i]*mag[i]+1e-12)).coerceIn(.04,1.0)) else 1.0
            val hp=if(i<3) (i+1)/4.0 else 1.0
            (mag[i]*gain*hp).toFloat()
        }
    }
    @Synchronized fun snapshot(now: Long): NoiseSnapshot {
        val calibrated=floor>0 && !active
        val drift=if(calibrated) 20*log10((idle+1e-9)/(floor+1e-9)) else 0.0
        val grade=when {
            !calibrated -> SignalGrade.UNAVAILABLE
            abs(drift)>12 || spread>18 -> SignalGrade.POOR
            abs(drift)>6 || spread>10 -> SignalGrade.FAIR
            else -> SignalGrade.GOOD
        }
        return NoiseSnapshot(calibrated,active,if(active) ((now-start).toDouble()/duration).coerceIn(0.0,1.0) else if(calibrated) 1.0 else 0.0,
            floor,spread,live,drift,grade,failure)
    }
    @Synchronized fun reset() { active=false; floor=0.0; power=DoubleArray(0); rmsSamples.clear(); failure=null }
    @Synchronized fun estimatedSnr(rms: Double): Double? =
        if(floor>0 && !active) 10*log10(((rms*rms-floor*floor).coerceAtLeast(1e-14))/(floor*floor)) else null
}

data class AudioQuality(val grade: SignalGrade, val snrDb: Double?, val clipping: Double,
    val impactRate: Double, val calibrated: Boolean, val driftDb: Double, val reason: String)

object QualityRules {
    fun audio(calibrated: Boolean,snr: Double?,clip: Double,frames: Int,drift: Double,onsets: Double,spread: Double=0.0): AudioQuality {
        val reason=when {
            frames<10 -> "AUDIO_UNAVAILABLE"
            !calibrated || snr==null -> "NO_NOISE_CALIBRATION"
            clip>.01 -> "AUDIO_CLIPPING"
            spread>18 -> "UNSTABLE_NOISE"
            abs(drift)>12 -> "NOISE_CHANGED"
            snr<3 -> "LOW_AUDIO_SNR"
            onsets<=0 -> "NO_DETECTABLE_IMPACTS"
            else -> "OK"
        }
        val grade=when {
            frames<10 -> SignalGrade.UNAVAILABLE
            reason!="OK" -> SignalGrade.POOR
            snr!!<8 || clip>.002 || abs(drift)>6 || spread>10 -> SignalGrade.FAIR
            else -> SignalGrade.GOOD
        }
        return AudioQuality(grade,snr,clip,onsets,calibrated,drift,reason)
    }
    fun visual(brightness: Double,sharpness: Double,tracking: Double,cameraShift: Double): String = when {
        tracking<.3 -> "TRACKING_LOST"
        brightness<20 || brightness>235 -> "LOW_LIGHT_OR_EXPOSURE"
        sharpness<4 -> "BLUR"
        cameraShift>3 -> "CAMERA_MOTION"
        else -> "OK"
    }
    fun route(visual: Boolean,audio: Boolean,sync: Boolean,available: Set<String>): String? = when {
        visual && audio && sync && "fusion" in available -> "fusion"
        visual && "image_only" in available -> "image_only"
        audio && "audio_only" in available -> "audio_only"
        else -> null
    }
}

data class TimedLevel(val ns: Long,val rms: Double)
data class SyncEstimate(val lagMs: Int?,val correlation: Double?,val pairs: Int) {
    val usable get()=lagMs!=null && correlation!=null && correlation>=.2 && abs(lagMs)<=150
}

/** Motion/energy correlation is an event-alignment proxy, not hardware clock calibration. */
object EventAlignment {
    fun estimate(frames: List<MotionFrame>,audio: List<TimedLevel>): SyncEstimate {
        if(frames.size<8 || audio.size<20) return SyncEstimate(null,null,0)
        var best=-2.0; var lag=0; var nBest=0
        for(ms in -250..250 step 25) {
            val x=ArrayList<Double>(); val y=ArrayList<Double>()
            var j=0
            for(f in frames) {
                val target=f.ns+ms*1_000_000L
                while(j+1<audio.size && abs(audio[j+1].ns-target)<abs(audio[j].ns-target)) j++
                if(abs(audio[j].ns-target)<=50_000_000L) { x.add(f.speed); y.add(audio[j].rms) }
            }
            if(x.size<8) continue
            val mx=x.average(); val my=y.average()
            val xx=x.sumOf { (it-mx).pow(2) }; val yy=y.sumOf { (it-my).pow(2) }
            if(xx<1e-10 || yy<1e-12) continue
            val r=x.indices.sumOf { (x[it]-mx)*(y[it]-my) }/sqrt(xx*yy)
            if(r>best) { best=r; lag=ms; nBest=x.size }
        }
        return if(nBest==0) SyncEstimate(null,null,0) else SyncEstimate(lag,best.coerceIn(-1.0,1.0),nBest)
    }
}
