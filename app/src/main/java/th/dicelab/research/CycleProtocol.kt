package th.dicelab.research

import kotlin.math.abs

data class PipReading(val faces: List<Int>, val confidence: Double) {
    val signature get()=faces.sorted()
    val usable get()=faces.size==3 && faces.all { it in 1..6 } && confidence>=.75
}
data class CycleObservation(
    val ns: Long, val motion: Double, val closedSimilarity: Double, val pips: PipReading?
)
enum class CyclePhase { SETUP, WAIT_OPEN, OPEN_READY, COVERED, SHAKING, LOCKING, WAIT_REVEAL, SAVING }
sealed class CycleEvent {
    object None: CycleEvent()
    object ShakeStarted: CycleEvent()
    object Lock: CycleEvent()
    data class Missed(val reason: String): CycleEvent()
    data class Reveal(val reading: PipReading): CycleEvent()
}

/** Fixed-camera protocol. A reveal before a stable closed state never produces a prediction. */
class CycleProtocol {
    var phase=CyclePhase.SETUP
        private set
    private var stableSince=0L
    private var shakeSince=0L
    private var lastMove=0L
    private var movingSamples=0
    private var signature: List<Int>?=null
    private var lastNs=0L

    fun start() { reset(); phase=CyclePhase.WAIT_OPEN }
    fun reset() { phase=CyclePhase.SETUP; stableSince=0; shakeSince=0; lastMove=0
        movingSamples=0; signature=null; lastNs=0 }
    fun locked() { if(phase==CyclePhase.LOCKING) { phase=CyclePhase.WAIT_REVEAL; clearStable() } }
    fun saved() { if(phase==CyclePhase.SAVING || phase==CyclePhase.WAIT_REVEAL) {
        phase=CyclePhase.WAIT_OPEN; clearStable(); movingSamples=0
    } }
    private fun clearStable() { stableSince=0; signature=null }
    private fun stable(now: Long, key: List<Int>, duration: Long): Boolean {
        if(signature!=key || stableSince==0L) { signature=key; stableSince=now; return false }
        return now-stableSince>=duration
    }
    private fun miss(reason: String): CycleEvent {
        phase=CyclePhase.LOCKING; clearStable()
        return CycleEvent.Missed(reason)
    }

    fun observe(o: CycleObservation): CycleEvent {
        if(o.ns<=lastNs || !o.motion.isFinite() || !o.closedSimilarity.isFinite()) return CycleEvent.None
        // A long gap invalidates stability and an in-flight shake.
        if(lastNs>0 && o.ns-lastNs>1_500_000_000L) {
            clearStable(); movingSamples=0
            if(phase==CyclePhase.SHAKING) { lastNs=o.ns; return miss("FRAME_GAP") }
        }
        lastNs=o.ns
        val open=o.pips?.takeIf { it.usable }
        val closed=open==null && o.closedSimilarity>=.88
        val still=o.motion<=.012
        val moving=o.motion>=.025
        when(phase) {
            CyclePhase.SETUP, CyclePhase.LOCKING, CyclePhase.SAVING -> Unit
            CyclePhase.WAIT_OPEN -> {
                if(open!=null && still) {
                    if(stable(o.ns,open.signature,700_000_000L)) { phase=CyclePhase.OPEN_READY; clearStable() }
                } else clearStable()
            }
            CyclePhase.OPEN_READY -> {
                if(closed && still) {
                    if(stable(o.ns,listOf(0),400_000_000L)) {
                        phase=CyclePhase.COVERED; clearStable(); movingSamples=0
                    }
                } else clearStable()
            }
            CyclePhase.COVERED -> {
                if(open!=null) { phase=CyclePhase.WAIT_OPEN; clearStable(); movingSamples=0 }
                else {
                    movingSamples=if(moving) movingSamples+1 else 0
                    if(movingSamples>=2) {
                        phase=CyclePhase.SHAKING; shakeSince=o.ns; lastMove=o.ns; clearStable()
                        return CycleEvent.ShakeStarted
                    }
                }
            }
            CyclePhase.SHAKING -> {
                if(open!=null) return miss("EARLY_REVEAL")
                if(moving) lastMove=o.ns
                if(o.ns-shakeSince>20_000_000_000L) return miss("SHAKE_TIMEOUT")
                if(closed && still) {
                    if(stable(o.ns,listOf(0),800_000_000L) && o.ns-lastMove>=800_000_000L &&
                        o.ns-shakeSince>=400_000_000L) {
                        phase=CyclePhase.LOCKING; clearStable(); return CycleEvent.Lock
                    }
                } else clearStable()
            }
            CyclePhase.WAIT_REVEAL -> {
                if(open!=null && still) {
                    if(stable(o.ns,open.signature,900_000_000L)) {
                        phase=CyclePhase.SAVING; clearStable(); return CycleEvent.Reveal(open)
                    }
                } else clearStable()
            }
        }
        return CycleEvent.None
    }
}
