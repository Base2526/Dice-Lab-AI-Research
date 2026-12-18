package th.dicelab.research
import org.junit.Assert.*
import org.junit.Test

class CoreTest {
    @Test fun distributionAndEv() {
        val p=DiceMath.distribution()
        assertEquals(1.0,p.sum(),1e-12)
        assertEquals(91.0/216,1-p[0],1e-12)
        assertEquals(-34.0/216,DiceMath.ev(p,doubleArrayOf(-1.0,1.0,1.0,1.0)),1e-12)
        assertEquals(57.0/216,DiceMath.ev(p,doubleArrayOf(-1.0,2.0,2.0,2.0)),1e-12)
    }
    @Test fun selectionAndIntervals() {
        val e=Estimate(4,doubleArrayOf(.3,.5,.15,.05))
        assertEquals(4,Selection.choose(listOf(e),.65,false,true)?.number)
        assertNull(Selection.choose(listOf(e),.65,true,true))
        assertNull(Selection.choose(listOf(e),.65,false,false))
        assertNull(DiceMath.wilson(0,0))
        assertEquals(27,Features.names.size)
    }
}

class StateTest {
    @Test fun roundCannotRevealBeforeLock() {
        val m=RoundStateMachine()
        m.move(RoundState.READY); m.move(RoundState.SHAKING); m.move(RoundState.SETTLING)
        try { m.move(RoundState.COMPLETED); fail("Expected invalid transition") }
        catch(expected: IllegalArgumentException) { }
        m.move(RoundState.ANALYZING); m.move(RoundState.RESULT_READY)
        m.move(RoundState.AWAITING_GROUND_TRUTH); m.move(RoundState.COMPLETED)
        m.move(RoundState.READY)
        assertEquals(RoundState.READY,m.state)
    }
}

class CupSuggestionTest {
    @Test fun requiresStableHighScoringCandidates() {
        val stable=StableCupSuggestion()
        val a=CupSuggestion(.5f,.5f,.8)
        assertNull(stable.observe(a))
        assertNull(stable.observe(a.copy(score=.2)))
        assertNull(stable.observe(a))
        assertNull(stable.observe(a.copy(x=.51f)))
        assertNotNull(stable.observe(a))
        assertNull(stable.observe(a.copy(x=.8f)))
    }
}
