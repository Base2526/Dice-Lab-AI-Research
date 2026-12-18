package th.dicelab.research

import org.junit.Assert.*
import org.junit.Test

class CycleProtocolTest {
    private var ns=1_000_000_000L
    private val pips=PipReading(listOf(6,1,4),.95)
    private fun tick(p: CycleProtocol, motion: Double=0.0, closed: Double=0.0, open: Boolean=false): CycleEvent {
        ns+=200_000_000L
        return p.observe(CycleObservation(ns,motion,closed,if(open) pips else null))
    }
    private fun cover(p: CycleProtocol) {
        p.start()
        repeat(6) { tick(p,open=true) }
        assertEquals(CyclePhase.OPEN_READY,p.phase)
        repeat(4) { tick(p,closed=.96) }
        assertEquals(CyclePhase.COVERED,p.phase)
        tick(p,.05); assertSame(CycleEvent.ShakeStarted,tick(p,.06))
    }
    @Test fun locksBeforeRevealedLabelsAndRepeats() {
        val p=CycleProtocol(); cover(p)
        var event: CycleEvent=CycleEvent.None
        repeat(6) { val e=tick(p,closed=.97); if(e!==CycleEvent.None) event=e }
        assertSame(CycleEvent.Lock,event)
        assertEquals(CyclePhase.LOCKING,p.phase)
        assertSame(CycleEvent.None,tick(p,open=true))
        p.locked()
        repeat(6) { val e=tick(p,open=true); if(e!==CycleEvent.None) event=e }
        assertEquals(listOf(1,4,6),(event as CycleEvent.Reveal).reading.signature)
        p.saved()
        assertEquals(CyclePhase.WAIT_OPEN,p.phase)
    }
    @Test fun earlyRevealAndDroppedFramesNeverLockPrediction() {
        val p=CycleProtocol(); cover(p)
        val e=tick(p,open=true) as CycleEvent.Missed
        assertEquals("EARLY_REVEAL",e.reason)
        assertEquals(CyclePhase.LOCKING,p.phase)
        p.reset(); cover(p)
        ns+=2_000_000_000L
        assertEquals("FRAME_GAP",(tick(p,closed=.95) as CycleEvent.Missed).reason)
    }
    @Test fun unstableOrLowConfidencePipsCannotReveal() {
        val p=CycleProtocol(); p.start()
        repeat(10) { ns+=200_000_000; p.observe(CycleObservation(ns,0.0,0.0,PipReading(listOf(1,2,3),.4))) }
        assertEquals(CyclePhase.WAIT_OPEN,p.phase)
    }
}
