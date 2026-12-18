package th.dicelab.research

import org.opencv.android.OpenCVLoader
import org.opencv.core.*
import org.opencv.imgproc.Imgproc
import org.opencv.video.Video
import kotlin.math.*

data class FlowMeasurement(
    val dx: Double = 0.0, val dy: Double = 0.0, val relativeSpeed: Double = 0.0,
    val backgroundShift: Double = 0.0, val quality: Double = 0.0,
    val foregroundPoints: Int = 0, val backgroundPoints: Int = 0
)

data class CupSuggestion(val x: Float, val y: Float, val score: Double)

/** Require repeated shape candidates before moving the quick-mode ROI. */
class StableCupSuggestion {
    private var previous: CupSuggestion?=null
    private var count=0
    fun observe(candidate: CupSuggestion?): CupSuggestion? {
        if(candidate==null || candidate.score<.5) { previous=null; count=0; return null }
        val old=previous
        count=if(old!=null && hypot((candidate.x-old.x).toDouble(),(candidate.y-old.y).toDouble())<.06) count+1 else 1
        previous=candidate
        return candidate.takeIf { count>=3 }
    }
}

/** Sparse optical flow on the same 96 x 128 luminance grid used by the legacy tracker.
 * Background translation is a local approximation. A suggestion needs user confirmation.
 */
class OpticalFlow {
    companion object {
        val available: Boolean by lazy {
            runCatching { OpenCVLoader.initLocal() }.getOrDefault(false)
        }
        private fun median(values: List<Double>): Double {
            if (values.isEmpty()) return 0.0
            val s=values.sorted()
            return (s[(s.size-1)/2]+s[s.size/2])/2
        }
    }

    private fun image(values: IntArray, w: Int, h: Int): Mat {
        require(values.size==w*h)
        val bytes=ByteArray(values.size) { values[it].coerceIn(0,255).toByte() }
        return Mat(h,w,CvType.CV_8UC1).also { it.put(0,0,bytes) }
    }

    fun measure(previous: IntArray, current: IntArray, w: Int, h: Int, cx: Float, cy: Float): FlowMeasurement {
        if (!available || previous.size!=w*h || current.size!=w*h) return FlowMeasurement()
        val old=image(previous,w,h); val next=image(current,w,h)
        val fg=Mat.zeros(h,w,CvType.CV_8UC1); val bg=Mat.zeros(h,w,CvType.CV_8UC1)
        try {
            val x=(cx*w).toInt(); val y=(cy*h).toInt()
            Imgproc.rectangle(fg, Point(max(0,x-14).toDouble(),max(0,y-19).toDouble()),
                Point(min(w-1,x+14).toDouble(),min(h-1,y+19).toDouble()),Scalar(255.0),-1)
            Imgproc.rectangle(bg,Point(2.0,2.0),Point((w-3).toDouble(),(h-3).toDouble()),Scalar(255.0),-1)
            Imgproc.rectangle(bg,Point(max(0,x-20).toDouble(),max(0,y-25).toDouble()),
                Point(min(w-1,x+20).toDouble(),min(h-1,y+25).toDouble()),Scalar(0.0),-1)
            fun track(mask: Mat): Pair<List<Pair<Double,Double>>,Int> {
                val corners=MatOfPoint(); val from=MatOfPoint2f(); val to=MatOfPoint2f()
                val status=MatOfByte(); val error=MatOfFloat()
                try {
                    Imgproc.goodFeaturesToTrack(old,corners,80,0.01,3.0,mask)
                    val pts=corners.toArray()
                    if (pts.size<3) return emptyList<Pair<Double,Double>>() to pts.size
                    from.fromArray(*pts)
                    Video.calcOpticalFlowPyrLK(old,next,from,to,status,error,Size(15.0,15.0),2)
                    val dest=to.toArray(); val valid=status.toArray(); val errors=error.toArray()
                    val moves=pts.indices.mapNotNull { i ->
                        if (i>=valid.size || valid[i].toInt()==0 || i>=dest.size ||
                            i>=errors.size || !errors[i].isFinite() || errors[i]>35f) null
                        else {
                            val dx=dest[i].x-pts[i].x; val dy=dest[i].y-pts[i].y
                            if (!dx.isFinite() || !dy.isFinite() || hypot(dx,dy)>16) null else dx to dy
                        }
                    }
                    return moves to pts.size
                } finally {
                    corners.release(); from.release(); to.release(); status.release(); error.release()
                }
            }
            val (foreground,found)=track(fg); val (background,_)=track(bg)
            if (foreground.size<4 || background.size<4)
                return FlowMeasurement(foregroundPoints=foreground.size,backgroundPoints=background.size)
            val fx=median(foreground.map { it.first }); val fy=median(foreground.map { it.second })
            val bx=median(background.map { it.first }); val by=median(background.map { it.second })
            val residual=median(foreground.map { hypot(it.first-fx,it.second-fy) })
            val q=(foreground.size.toDouble()/max(8,found)).coerceIn(0.0,1.0) *
                (1.0/(1.0+residual)).coerceIn(0.0,1.0)
            return FlowMeasurement(fx,fy,hypot(fx-bx,fy-by),hypot(bx,by),q,foreground.size,background.size)
        } finally { old.release(); next.release(); fg.release(); bg.release() }
    }

    /** Shape-only candidate. It may be a non-cup object and must be confirmed. */
    fun suggest(values: IntArray, w: Int, h: Int): CupSuggestion? {
        if (!available || values.size!=w*h) return null
        val src=image(values,w,h); val edges=Mat(); val hierarchy=Mat()
        val kernel=Imgproc.getStructuringElement(Imgproc.MORPH_RECT,Size(3.0,3.0))
        val contours=ArrayList<MatOfPoint>()
        try {
            Imgproc.Canny(src,edges,45.0,120.0)
            Imgproc.morphologyEx(edges,edges,Imgproc.MORPH_CLOSE,kernel)
            Imgproc.findContours(edges,contours,hierarchy,Imgproc.RETR_EXTERNAL,Imgproc.CHAIN_APPROX_SIMPLE)
            return contours.mapNotNull { c ->
                val r=Imgproc.boundingRect(c)
                val area=r.area()/(w*h)
                val aspect=r.width.toDouble()/max(1,r.height)
                if (area !in .025.. .55 || aspect !in .45..2.0 || r.x<=1 || r.y<=1 ||
                    r.x+r.width>=w-1 || r.y+r.height>=h-1) return@mapNotNull null
                val fill=(Imgproc.contourArea(c)/r.area()).coerceIn(0.0,1.0)
                val x=(r.x+r.width/2.0)/w; val y=(r.y+r.height/2.0)/h
                val score=fill-0.5*hypot(x-.5,y-.5)
                CupSuggestion(x.toFloat(),y.toFloat(),score)
            }.maxByOrNull { it.score }
        } finally {
            contours.forEach { it.release() }; src.release(); edges.release(); hierarchy.release(); kernel.release()
        }
    }
}
