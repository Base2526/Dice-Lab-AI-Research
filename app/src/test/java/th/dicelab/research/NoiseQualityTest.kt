package th.dicelab.research

import org.junit.Assert.*
import org.junit.Test
import kotlin.math.sin

class NoiseQualityTest {
    @Test fun calibrationRequiresEightSeconds() {
        val p=NoiseProfile()
        p.begin(0)
        for(i in 0..78) p.observe(i*100_000_000L,.01,DoubleArray(8) { .01 },true)
        assertFalse(p.snapshot(7_800_000_000L).calibrated)
        p.observe(8_000_000_000L,.01,DoubleArray(8) { .01 },true)
        val s=p.snapshot(8_000_000_000L)
        assertTrue(s.calibrated); assertEquals(.01,s.floor,1e-9)
        assertEquals(SignalGrade.GOOD,s.grade)
        assertNotNull(p.estimatedSnr(.1))
        p.reset(); assertFalse(p.snapshot(9_000_000_000L).calibrated)
    }
    @Test fun silentCalibrationIsRejected() {
        val p=NoiseProfile(); p.begin(0)
        for(i in 0..80) p.observe(i*100_000_000L,0.0,DoubleArray(8),true)
        assertFalse(p.snapshot(8_000_000_000L).calibrated)
        assertEquals("NO_SIGNAL",p.snapshot(8_000_000_000L).failure)
    }
    @Test fun gatesAndRouting() {
        assertEquals(SignalGrade.GOOD,QualityRules.audio(true,12.0,0.0,50,0.0,2.0).grade)
        assertEquals("AUDIO_CLIPPING",QualityRules.audio(true,12.0,.1,50,0.0,2.0).reason)
        assertEquals("LOW_AUDIO_SNR",QualityRules.audio(true,1.0,0.0,50,0.0,2.0).reason)
        assertEquals("NO_NOISE_CALIBRATION",QualityRules.audio(false,null,0.0,50,0.0,2.0).reason)
        assertEquals("TRACKING_LOST",QualityRules.visual(100.0,10.0,.1,0.0))
        val all=setOf("fusion","image_only","audio_only")
        assertEquals("fusion",QualityRules.route(true,true,true,all))
        assertEquals("image_only",QualityRules.route(true,true,false,all))
        assertEquals("audio_only",QualityRules.route(false,true,false,all))
        assertNull(QualityRules.route(false,false,false,all))
    }
    @Test fun alignmentUsesEventProxy() {
        val frames=(0..39).map { i ->
            MotionFrame(i*50_000_000L,2+sin(i*.71),.9,100.0,20.0,.5f,.5f,1f,0)
        }
        val audio=(0..39).map { i -> TimedLevel(i*50_000_000L,2+sin(i*.71)) }
        val s=EventAlignment.estimate(frames,audio)
        assertTrue(s.usable); assertEquals(0,s.lagMs)
        assertFalse(EventAlignment.estimate(frames,emptyList()).usable)
    }
}
