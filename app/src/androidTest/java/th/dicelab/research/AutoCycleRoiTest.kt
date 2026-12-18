package th.dicelab.research

import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.opencv.core.*
import org.opencv.imgproc.Imgproc
import java.nio.ByteBuffer

@RunWith(AndroidJUnit4::class)
class AutoCycleRoiTest {
    private fun open(count: Int=3): Mat {
        val m=Mat(240,400,CvType.CV_8UC1,Scalar(70.0))
        val patterns=listOf(listOf(4),listOf(0,8),listOf(0,4,8))
        repeat(count) { i ->
            val x=105+i*55; val y=96; val side=48
            Imgproc.rectangle(m,Point(x.toDouble(),y.toDouble()),Point((x+side).toDouble(),(y+side).toDouble()),Scalar(235.0),-1)
            patterns[i].forEach { c ->
                Imgproc.circle(m,Point(x+side*(.25+.25*(c%3)),y+side*(.25+.25*(c/3))),3,Scalar(20.0),-1)
            }
        }
        return m
    }
    private fun frame(m: Mat, rotation: Int=0): LumaFrame {
        val b=ByteArray(m.rows()*m.cols()); m.get(0,0,b)
        return LumaFrame(ByteBuffer.wrap(b),m.cols(),m.rows(),m.cols(),1,rotation,0)
    }
    @Test fun findsStationAndCapturesLidWithoutDragging() {
        assertTrue(OpticalFlow.available)
        val a=open(); val lid=Mat(240,400,CvType.CV_8UC1,Scalar(70.0))
        Imgproc.rectangle(lid,Point(85.0,75.0),Point(285.0,163.0),Scalar(150.0),-1)
        try {
            val cycle=CycleVision(); val auto=AutoCycleRoi(cycle)
            var ns=1_000_000_000L
            val events=mutableListOf<AutoRoiEvent>()
            fun tick(m: Mat) {
                events.add(auto.observe(frame(m),ns)); ns+=350_000_000L
            }
            repeat(4) { tick(a) }
            assertTrue("Open dice: $events",events.contains(AutoRoiEvent.PlaceLid))
            assertFalse(cycle.calibrated)
            repeat(6) { tick(lid) }
            assertTrue("Lid: $events",events.contains(AutoRoiEvent.Proposed))
            tick(a)
            assertTrue("Moved lid: $events",events.contains(AutoRoiEvent.ReferenceChanged))
            assertFalse(cycle.calibrated)
            repeat(7) { tick(lid) }
            assertTrue("Ready: $events",events.contains(AutoRoiEvent.Ready))
            assertTrue(cycle.calibrated); assertFalse(auto.active)
            val r=cycle.roi
            assertTrue(r.left<85f/400 && r.right>285f/400)
            assertTrue(r.top<75f/240 && r.bottom>163f/240)
        } finally { a.release(); lid.release() }
    }
    @Test fun rejectsIncompleteDiceAndHandlesRotation() {
        assertTrue(OpticalFlow.available)
        val a=open(2); val upright=open(); val raw=Mat()
        try {
            val auto=AutoCycleRoi(CycleVision())
            repeat(8) { assertSame(AutoRoiEvent.None,auto.observe(frame(a),1_000_000_000L+it*350_000_000L)) }
            Core.rotate(upright,raw,Core.ROTATE_90_COUNTERCLOCKWISE)
            val img=uprightGray(frame(raw,90),CycleRoi(0f,0f,1f,1f),960.0)
            val expected=ByteArray(upright.rows()*upright.cols()); upright.get(0,0,expected)
            assertEquals(upright.cols(),img.width); assertEquals(upright.rows(),img.height)
            assertArrayEquals(expected,img.bytes)
        } finally { a.release(); upright.release(); raw.release() }
    }
}
