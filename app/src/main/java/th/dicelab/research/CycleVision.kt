package th.dicelab.research

import org.opencv.core.*
import org.opencv.imgproc.Imgproc
import kotlin.math.*

/** Coordinates in the upright, unmirrored camera image. */
data class CycleRoi(val left: Float=.10f,val top: Float=.20f,val right: Float=.90f,val bottom: Float=.80f) {
    val width get()=right-left
    val height get()=bottom-top
}

data class CycleEvidence(val gray: ByteArray, val width: Int, val height: Int)
data class GrayImage(val bytes: ByteArray, val width: Int, val height: Int) {
    fun mat(): Mat = Mat(height,width,CvType.CV_8UC1).also { it.put(0,0,bytes) }
}

/** Copies an upright crop while the camera buffer is valid. */
fun uprightGray(frame: LumaFrame, roi: CycleRoi, maxSide: Double): GrayImage {
    val uw=if(frame.rotation==90 || frame.rotation==270) frame.height else frame.width
    val uh=if(frame.rotation==90 || frame.rotation==270) frame.width else frame.height
    val rw=uw*roi.width; val rh=uh*roi.height
    val scale=min(1.0,maxSide/max(rw,rh))
    val w=(rw*scale).toInt().coerceAtLeast(32); val h=(rh*scale).toInt().coerceAtLeast(32)
    val bytes=ByteArray(w*h); val b=frame.bytes; val base=b.position()
    fun axis(n: Int,start: Float,span: Float,limit: Int,invert: Boolean)=IntArray(n) { i ->
        val v=start+(i+.5f)/n*span
        ((if(invert) 1-v else v)*limit).toInt().coerceIn(0,limit-1)
    }
    if(frame.rotation==90 || frame.rotation==270) {
        val xx=axis(h,roi.top,roi.height,frame.width,frame.rotation==270)
        val yy=axis(w,roi.left,roi.width,frame.height,frame.rotation==90)
        for(y in 0 until h) {
            val col=base+xx[y]*frame.pixelStride
            for(x in 0 until w) bytes[y*w+x]=b.get(col+yy[x]*frame.rowStride)
        }
    } else {
        val xx=axis(w,roi.left,roi.width,frame.width,frame.rotation==180)
        val yy=axis(h,roi.top,roi.height,frame.height,frame.rotation==180)
        for(y in 0 until h) {
            val row=base+yy[y]*frame.rowStride
            for(x in 0 until w) bytes[y*w+x]=b.get(row+xx[x]*frame.pixelStride)
        }
    }
    return GrayImage(bytes,w,h)
}
data class CycleSnapshot(val observation: CycleObservation, val grid: IntArray, val contrast: Double,
                         val evidence: CycleEvidence?=null)

/** Fixed ROI, calibrated closed-lid appearance, and visible-face recognition.
 * All buffers are copied before the CameraX callback returns.
 */
class CycleVision {
    @Volatile var roi=CycleRoi()
        private set
    @Volatile var latest: CycleSnapshot?=null
        private set
    @Volatile private var closedGrid: IntArray?=null
    @Volatile var evidenceEnabled=false
    private var previous: IntArray?=null
    private var lastNs=0L
    private val detector=VisibleDiceDetector()

    @Synchronized fun setRoi(value: CycleRoi) {
        require(value.left>=0 && value.top>=0 && value.right<=1 && value.bottom<=1 &&
            value.width>=.15f && value.height>=.15f)
        roi=value; closedGrid=null; previous=null; latest=null; lastNs=0
    }
    @Synchronized fun captureClosed(now: Long=System.nanoTime()): Boolean {
        val s=latest ?: return false
        if(now-s.observation.ns !in 0L..1_000_000_000L || s.observation.motion>.012 ||
            s.observation.pips!=null || s.contrast<8) return false
        closedGrid=s.grid.copyOf()
        return true
    }
    val calibrated get()=closedGrid!=null

    private fun mean(a: IntArray)=a.average()
    private fun contrast(a: IntArray, m: Double): Double = sqrt(a.sumOf { (it-m).pow(2) }/a.size)
    private fun similarity(a: IntArray,b: IntArray): Double {
        val ma=mean(a); val mb=mean(b)
        val sa=contrast(a,ma); val sb=contrast(b,mb)
        if(sa<8 || sb<8) return 0.0
        return (a.indices.sumOf { (a[it]-ma)*(b[it]-mb) }/(a.size*sa*sb)).coerceIn(0.0,1.0)
    }

    @Synchronized fun analyze(frame: LumaFrame, now: Long=System.nanoTime()): CycleObservation? {
        if(lastNs!=0L && now-lastNs<180_000_000L) return null
        lastNs=now
        val image=uprightGray(frame,roi,640.0)
        val (bytes,w,h)=image
        val mat=Mat(h,w,CvType.CV_8UC1); val small=Mat()
        try {
            mat.put(0,0,bytes)
            Imgproc.resize(mat,small,Size(96.0,96.0),0.0,0.0,Imgproc.INTER_AREA)
            val raw=ByteArray(96*96); small.get(0,0,raw)
            val grid=IntArray(raw.size) { raw[it].toInt() and 255 }
            val old=previous
            val motion=if(old==null) 1.0 else {
                // Remove a uniform brightness shift before measuring inter-frame change.
                val shift=mean(grid)-mean(old)
                grid.indices.sumOf { abs(grid[it]-old[it]-shift) }/grid.size/255.0
            }
            previous=grid
            val c=contrast(grid,mean(grid))
            val similarity=closedGrid?.let { similarity(grid,it) } ?: 0.0
            val pips=if(OpticalFlow.available && similarity<.88) runCatching { detector.read(mat) }.getOrNull() else null
            val obs=CycleObservation(now,motion,similarity,pips)
            val evidence=if(evidenceEnabled && pips?.usable==true) CycleEvidence(bytes,w,h) else null
            latest=CycleSnapshot(obs,grid,c,evidence)
            return obs
        } finally { mat.release(); small.release() }
    }
}

/** Reads three visible top faces in a fixed, approximately overhead view.
 * Ambiguous, overlapping or extra candidates are rejected.
 */
class VisibleDiceDetector {
    private data class Candidate(val rect: Rect,val face: Int,val score: Double)
    private val patterns=listOf(
        setOf(4), setOf(0,8), setOf(0,4,8), setOf(0,2,6,8),
        setOf(0,2,4,6,8), setOf(0,2,3,5,6,8)
    )
    private fun variants(base: Set<Int>): Set<Set<Int>> {
        val out=mutableSetOf<Set<Int>>()
        for(mirror in 0..1) {
            var p=base.map { i -> val x=i%3; val y=i/3; y*3+(if(mirror==1) 2-x else x) }.toSet()
            repeat(4) {
                out.add(p)
                p=p.map { i -> val x=i%3; val y=i/3; x*3+(2-y) }.toSet()
            }
        }
        return out
    }
    private val allowed=patterns.map(::variants)
    private fun iou(a: Rect,b: Rect): Double {
        val w=(min(a.x+a.width,b.x+b.width)-max(a.x,b.x)).coerceAtLeast(0)
        val h=(min(a.y+a.height,b.y+b.height)-max(a.y,b.y)).coerceAtLeast(0)
        val overlap=(w*h).toDouble()
        return overlap/(a.area()+b.area()-overlap).coerceAtLeast(1.0)
    }
    private fun ordered(points: Array<Point>): Array<Point> {
        val cx=points.map { it.x }.average(); val cy=points.map { it.y }.average()
        val ring=points.sortedBy { atan2(it.y-cy,it.x-cx) }
        val start=ring.indices.minByOrNull { ring[it].x+ring[it].y } ?: 0
        return Array(4) { ring[(start+it)%4] }
    }
    private fun pips(face: Mat, inverse: Boolean): Pair<Int,Double>? {
        val inner=face.submat(Rect(11,11,74,74)); val binary=Mat(); val hierarchy=Mat()
        val contours=ArrayList<MatOfPoint>()
        try {
            Imgproc.threshold(inner,binary,0.0,255.0,
                (if(inverse) Imgproc.THRESH_BINARY_INV else Imgproc.THRESH_BINARY) or Imgproc.THRESH_OTSU)
            Imgproc.findContours(binary,contours,hierarchy,Imgproc.RETR_EXTERNAL,Imgproc.CHAIN_APPROX_SIMPLE)
            val cells=mutableSetOf<Int>(); val scores=ArrayList<Double>()
            for(c in contours) {
                val area=Imgproc.contourArea(c)
                if(area<55 || area>650) continue
                val curve=MatOfPoint2f(*c.toArray())
                val perimeter=try { Imgproc.arcLength(curve,true) } finally { curve.release() }
                if(perimeter<=0) continue
                val circularity=(4*PI*area/(perimeter*perimeter)).coerceIn(0.0,1.0)
                if(circularity<.58) continue
                val r=Imgproc.boundingRect(c)
                if(r.x<=1 || r.y<=1 || r.x+r.width>=73 || r.y+r.height>=73) continue
                val x=(r.x+r.width/2.0+11)/96; val y=(r.y+r.height/2.0+11)/96
                val gx=((x-.25)/.25).roundToInt(); val gy=((y-.25)/.25).roundToInt()
                if(gx !in 0..2 || gy !in 0..2) return null
                val distance=hypot(x-(.25+.25*gx),y-(.25+.25*gy))
                if(distance>.14 || !cells.add(gy*3+gx)) return null
                scores.add(.55*(1-distance/.20)+.45*circularity)
            }
            if(cells.size !in 1..6 || cells.size!=scores.size) return null
            val index=allowed.indexOfFirst { cells in it }
            if(index<0) return null
            return (index+1) to scores.average().coerceIn(0.0,1.0)
        } finally {
            contours.forEach { it.release() }; inner.release(); binary.release(); hierarchy.release()
        }
    }

    data class Located(val reading: PipReading, val bounds: List<Rect>)
    fun read(gray: Mat): PipReading? = detect(gray,false)?.reading
    /** Wider search for three dice in the full camera view. */
    fun locate(gray: Mat): Located? = detect(gray,true)
    private fun detect(gray: Mat, locating: Boolean): Located? {
        val blurred=Mat(); val edges=Mat(); val hierarchy=Mat()
        val contours=ArrayList<MatOfPoint>(); val candidates=ArrayList<Candidate>()
        val locatedRects=ArrayList<Rect>()
        var examined=0
        try {
            Imgproc.GaussianBlur(gray,blurred,Size(3.0,3.0),0.0)
            Imgproc.Canny(blurred,edges,40.0,100.0)
            Imgproc.findContours(edges,contours,hierarchy,Imgproc.RETR_LIST,Imgproc.CHAIN_APPROX_SIMPLE)
            val total=gray.rows().toDouble()*gray.cols()
            for(c in contours) {
                val area=Imgproc.contourArea(c)
                if(area !in total*(if(locating) .0008 else .004)..total*.32) continue
                val curve=MatOfPoint2f(*c.toArray()); val approx=MatOfPoint2f()
                try {
                    val perimeter=Imgproc.arcLength(curve,true)
                    Imgproc.approxPolyDP(curve,approx,.035*perimeter,true)
                    val points=approx.toArray()
                    if(points.size!=4) continue
                    val polygon=MatOfPoint(*points)
                    val convex=try { Imgproc.isContourConvex(polygon) } finally { polygon.release() }
                    if(!convex) continue
                    val rect=Imgproc.boundingRect(c)
                    val minSide=if(locating) 26 else 30
                    if(rect.width<minSide || rect.height<minSide) continue
                    val q=ordered(points)
                    val sides=q.indices.map { i -> hypot(q[i].x-q[(i+1)%4].x,q[i].y-q[(i+1)%4].y) }
                    val square=(sides.minOrNull()!!/sides.maxOrNull()!!.coerceAtLeast(1.0))
                    if(square<.62) continue
                    // A highly patterned scene is ambiguous and can be expensive to scan.
                    if(locating && ++examined>80) return null
                    val src=MatOfPoint2f(*q)
                    val dst=MatOfPoint2f(Point(0.0,0.0),Point(95.0,0.0),Point(95.0,95.0),Point(0.0,95.0))
                    val transform=Imgproc.getPerspectiveTransform(src,dst); val face=Mat()
                    try {
                        Imgproc.warpPerspective(blurred,face,transform,Size(96.0,96.0))
                        val reading=listOfNotNull(pips(face,true),pips(face,false)).maxByOrNull { it.second } ?: continue
                        val score=.80*reading.second+.20*square
                        if(score>=.75) {
                            if(locating && locatedRects.none { iou(it,rect)>.45 }) {
                                locatedRects.add(rect)
                                if(locatedRects.size>3) return null
                            }
                            candidates.add(Candidate(rect,reading.first,score))
                        }
                    } finally { src.release(); dst.release(); transform.release(); face.release() }
                } finally { curve.release(); approx.release() }
            }
            val distinct=ArrayList<Candidate>()
            for(c in candidates.sortedByDescending { it.score }) {
                if(distinct.none { iou(it.rect,c.rect)>.45 }) distinct.add(c)
            }
            if(distinct.size!=3) return null
            return Located(PipReading(distinct.map { it.face }.sorted(),distinct.minOf { it.score }),
                distinct.map { it.rect })
        } finally { contours.forEach { it.release() }; blurred.release(); edges.release(); hierarchy.release() }
    }
}
