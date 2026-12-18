package th.dicelab.research

import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.opencv.core.*
import org.opencv.imgproc.Imgproc
import java.nio.ByteBuffer

@RunWith(AndroidJUnit4::class)
class VisibleDiceTest {
    private fun image(faces: List<Int>): Mat {
        val a=Mat(180,400,CvType.CV_8UC1,Scalar(70.0))
        val dots=listOf(listOf(4),listOf(0,8),listOf(0,4,8),listOf(0,2,6,8),
            listOf(0,2,4,6,8),listOf(0,2,3,5,6,8))
        faces.forEachIndexed { i,n ->
            val x=15+i*98; val y=42; val size=80
            Imgproc.rectangle(a,Point(x.toDouble(),y.toDouble()),Point((x+size).toDouble(),(y+size).toDouble()),Scalar(235.0),-1)
            dots[n-1].forEach { c ->
                val xx=x+size*(.25+.25*(c%3)); val yy=y+size*(.25+.25*(c/3))
                Imgproc.circle(a,Point(xx,yy),5,Scalar(20.0),-1)
            }
        }
        return a
    }
    @Test fun readsThreeVisibleFacesAndRejectsMissingDice() {
        assertTrue(OpticalFlow.available)
        val detector=VisibleDiceDetector()
        val a=image(listOf(1,4,6)); val b=image(listOf(2,5))
        try {
            val found=detector.read(a)
            assertNotNull("Three clear faces",found)
            assertEquals(listOf(1,4,6),found!!.signature)
            assertTrue(found.confidence>=.75)
            assertNull(detector.read(b))
        } finally { a.release(); b.release() }
    }
    private fun frame(mat: Mat): LumaFrame {
        val data=ByteArray(mat.rows()*mat.cols()); mat.get(0,0,data)
        return LumaFrame(ByteBuffer.wrap(data),mat.cols(),mat.rows(),mat.cols(),1,0,0)
    }
    @Test fun calibratesClosedReferenceAndRetainsOnlyOptedInRevealEvidence() {
        assertTrue(OpticalFlow.available)
        val closed=Mat(180,400,CvType.CV_8UC1,Scalar(60.0)); val open=image(listOf(1,4,6))
        Imgproc.rectangle(closed,Point(70.0,25.0),Point(330.0,155.0),Scalar(180.0),-1)
        try {
            val v=CycleVision(); v.setRoi(CycleRoi(0f,0f,1f,1f)); v.evidenceEnabled=true
            val now=System.nanoTime(); val c=frame(closed)
            v.analyze(c,now-400_000_000L); v.analyze(c,now-200_000_000L)
            assertFalse(v.captureClosed(now+2_000_000_000L))
            assertTrue("Closed snapshot: ${v.latest}",v.captureClosed(now))
            val o=v.analyze(frame(open),now)!!
            assertEquals(listOf(1,4,6),o.pips?.signature)
            assertNotNull(v.latest?.evidence)
            assertTrue(o.closedSimilarity<.88)
        } finally { closed.release(); open.release() }
    }
}
