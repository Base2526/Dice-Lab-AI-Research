package th.dicelab.research

import kotlin.math.*

object DiceMath {
    fun counts(dice: List<Int>, number: Int): Int = dice.count { it == number }
    fun distribution(): DoubleArray = doubleArrayOf(125.0,75.0,15.0,1.0).map { it/216.0 }.toDoubleArray()
    fun ev(probabilities: DoubleArray, netPayoffs: DoubleArray, fee: Double = 0.0): Double {
        require(probabilities.size == netPayoffs.size && probabilities.isNotEmpty())
        require(probabilities.all { it.isFinite() && it >= 0 } && abs(probabilities.sum()-1) < 1e-6)
        return probabilities.indices.sumOf { probabilities[it]*netPayoffs[it] } - fee
    }
    fun wilson(hits: Int, n: Int): Pair<Double,Double>? {
        require(hits in 0..n)
        if(n==0) return null
        val z=1.95996398454
        val p=hits.toDouble()/n
        val d=1+z*z/n
        val c=(p+z*z/(2*n))/d
        val r=z*sqrt(p*(1-p)/n+z*z/(4.0*n*n))/d
        return (c-r).coerceAtLeast(0.0) to (c+r).coerceAtMost(1.0)
    }
    fun percent(p: Double) = "%.2f%%".format(java.util.Locale.US,p*100)
    fun requiredSamples(p: Double, margin: Double): Int {
        require(p in 0.0..1.0 && margin>0)
        return ceil(1.96*1.96*p*(1-p)/(margin*margin)).toInt()
    }
}

object Features {
    const val LEGACY_VERSION = "motion-audio-v2"
    const val VERSION = "motion-audio-v3"
    const val CYCLE_VERSION = "motion-audio-cycle-v1"
    val supportedVersions = setOf(LEGACY_VERSION, VERSION, CYCLE_VERSION)
    val names = listOf("duration_s","speed_mean_px","speed_max_px","speed_std_px",
        "track_quality","brightness","sharpness","audio_rms","audio_peak",
        "audio_filtered_centroid_hz","audio_filtered_flux","audio_filtered_onsets_per_s","audio_filtered_interval_s","audio_snr_db") +
        (0..12).map { "filtered_mfcc_$it" }
}

data class Estimate(val number: Int, val countProbabilities: DoubleArray) {
    val hitProbability get() = 1.0-countProbabilities[0]
}
object Selection {
    fun choose(estimates: List<Estimate>, threshold: Double, alreadySelected: Boolean, qualityOk: Boolean): Estimate? {
        if(alreadySelected || !qualityOk) return null
        return estimates.maxByOrNull { it.hitProbability }?.takeIf { it.hitProbability >= threshold }
    }
}

enum class RoundState { IDLE, READY, SHAKING, SETTLING, ANALYZING, RESULT_READY, AWAITING_GROUND_TRUTH, COMPLETED, INVALID }
class RoundStateMachine {
    var state=RoundState.IDLE
        private set
    fun reset() { state=RoundState.IDLE }
    fun move(next: RoundState) {
        val allowed=when(state) {
            RoundState.IDLE, RoundState.COMPLETED, RoundState.INVALID -> setOf(RoundState.READY)
            RoundState.READY -> setOf(RoundState.SHAKING,RoundState.INVALID)
            RoundState.SHAKING -> setOf(RoundState.SETTLING,RoundState.ANALYZING,RoundState.INVALID)
            RoundState.SETTLING -> setOf(RoundState.SHAKING,RoundState.ANALYZING,RoundState.INVALID)
            RoundState.ANALYZING -> setOf(RoundState.RESULT_READY,RoundState.INVALID)
            RoundState.RESULT_READY -> setOf(RoundState.AWAITING_GROUND_TRUTH,RoundState.INVALID)
            RoundState.AWAITING_GROUND_TRUTH -> setOf(RoundState.COMPLETED,RoundState.INVALID)
        }
        require(next in allowed) { "Invalid transition $state -> $next" }
        state=next
    }
}
