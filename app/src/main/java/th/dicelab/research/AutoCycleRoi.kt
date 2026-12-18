package th.dicelab.research

import org.opencv.core.*
import org.opencv.imgproc.Imgproc
import kotlin.math.*

sealed class AutoRoiEvent {
    object None: AutoRoiEvent()
    object PlaceLid: AutoRoiEvent()
    object Proposed: AutoRoiEvent()
    object ReferenceChanged: AutoRoiEvent()
    object Ready: AutoRoiEvent()
}

/** One stationary station. The operator shows the three dice, then covers them.
 * The lid is inferred from a stable local image change. Ambiguous scenes are rejected.
 */
class AutoCycleRoi(private val cycle: CycleVision) {
    private enum class Stage { DICE, LID, REFERENCE }
    @Volatile var active=true
        private set
    @Volatile var guide: CycleRoi?=null
        private set
    @Volatile var calibratedAutomatically=false
        private set
    private var stage=Stage.DICE
    private var lastNs=0L
    private var stableSince=0L
    private var lastBounds: Rect?=null
    private var lastSignature: List<Int>?=null
    private var open: GrayImage?=null
    private var dice=emptyList<Rect>()
    private var previous: GrayImage?=null
    private var search: Rect?=null
    private var dieSize=0
    private var referenceChanged=false
    private val detector=VisibleDiceDetector()
    private val full=CycleRoi(0f,0f,1f,1f)

    @Synchronized fun reset() {
        active=true; guide=null; calibratedAutomatically=false; stage=Stage.DICE; lastNs=0; stableSince=0
        lastBounds=null; lastSignature=null; open=null; previous=null; search=null; dice=emptyList()
        referenceChanged=false
        cycle.setRoi(CycleRoi())
    }
    @Synchronized fun disable() { active=false; guide=null; calibratedAutomatically=false; open=null; previous=null }
    private fun union(rs: List<Rect>): Rect {
        val x=rs.minOf { it.x }; val y=rs.minOf { it.y }
        return Rect(x,y,rs.maxOf { it.x+it.width }-x,rs.maxOf { it.y+it.height }-y)
    }
    private fun expand(r: Rect, pad: Int, w: Int, h: Int): Rect {
        val x=(r.x-pad).coerceAtLeast(0); val y=(r.y-pad).coerceAtLeast(0)
        val right=(r.x+r.width+pad).coerceAtMost(w); val bottom=(r.y+r.height+pad).coerceAtMost(h)
        return Rect(x,y,right-x,bottom-y)
    }
    private fun iou(a: Rect,b: Rect): Double {
        val w=(min(a.x+a.width,b.x+b.width)-max(a.x,b.x)).coerceAtLeast(0)
        val h=(min(a.y+a.height,b.y+b.height)-max(a.y,b.y)).coerceAtLeast(0)
        val i=(w*h).toDouble()
        return i/(a.area()+b.area()-i).coerceAtLeast(1.0)
    }
    private fun roi(r: Rect,w: Int,h: Int): CycleRoi {
        val box=expand(r,0,w,h)
        val width=max(box.width,ceil(.151*w).toInt()).coerceAtMost(w)
        val height=max(box.height,ceil(.151*h).toInt()).coerceAtMost(h)
        val x=(box.x+(box.width-width)/2).coerceIn(0,w-width)
        val y=(box.y+(box.height-height)/2).coerceIn(0,h-height)
        return CycleRoi(x.toFloat()/w,y.toFloat()/h,(x+width).toFloat()/w,(y+height).toFloat()/h)
    }
    private fun resetStability() { stableSince=0; lastBounds=null }

    // Median brightness change sampled across the view compensates for exposure shifts.
    private fun shift(a: GrayImage,b: GrayImage): Int {
        val hist=IntArray(511); var n=0
        for(i in a.bytes.indices step 16) {
            val d=(b.bytes[i].toInt() and 255)-(a.bytes[i].toInt() and 255)
            hist[d+255]++; n++
        }
        var count=0
        for(i in hist.indices) { count+=hist[i]; if(count>n/2) return i-255 }
        return 0
    }
    private fun motion(a: GrayImage,b: GrayImage,r: Rect): Double {
        val offset=shift(a,b); var sum=0.0; var n=0
        for(y in r.y until r.y+r.height step 3) for(x in r.x until r.x+r.width step 3) {
            val i=y*a.width+x
            sum+=abs((b.bytes[i].toInt() and 255)-(a.bytes[i].toInt() and 255)-offset); n++
        }
        return sum/n.coerceAtLeast(1)/255.0
    }
    private fun lidBounds(a: GrayImage,b: GrayImage,window: Rect): Rect? {
        val offset=shift(a,b)
        val maskBytes=ByteArray(a.bytes.size)
        for(y in window.y until window.y+window.height) for(x in window.x until window.x+window.width) {
            val i=y*a.width+x
            if(abs((b.bytes[i].toInt() and 255)-(a.bytes[i].toInt() and 255)-offset)>28) maskBytes[i]=255.toByte()
        }
        val raw=Mat(a.height,a.width,CvType.CV_8UC1); val joined=Mat(); val hierarchy=Mat()
        val k=((dieSize*.35).toInt().coerceIn(5,35) or 1)
        val kernel=Imgproc.getStructuringElement(Imgproc.MORPH_RECT,Size(k.toDouble(),k.toDouble()))
        val contours=ArrayList<MatOfPoint>()
        try {
            raw.put(0,0,maskBytes)
            Imgproc.morphologyEx(raw,joined,Imgproc.MORPH_CLOSE,kernel)
            Imgproc.findContours(joined,contours,hierarchy,Imgproc.RETR_EXTERNAL,Imgproc.CHAIN_APPROX_SIMPLE)
            val original=union(dice)
            return contours.map { Imgproc.boundingRect(it) }.filter { r ->
                val margin=(dieSize*.25).toInt()
                val coverage=dice.all { d ->
                    val cx=d.x+d.width/2; val cy=d.y+d.height/2
                    cx>=r.x-margin && cx<r.x+r.width+margin && cy>=r.y-margin && cy<r.y+r.height+margin
                }
                val changed=dice.all { d ->
                    var hits=0; var n=0
                    for(y in d.y until d.y+d.height step 3) for(x in d.x until d.x+d.width step 3) {
                        if(maskBytes[y*a.width+x].toInt()!=0) hits++
                        n++
                    }
                    hits>=n*.12
                }
                coverage && changed && r.area()>=original.area()*.65 &&
                    r.area()<a.width*a.height*.55 && r.width<=original.width+dieSize*4 &&
                    r.height<=original.height+dieSize*4 &&
                    r.x>window.x+1 && r.y>window.y+1 &&
                    r.x+r.width<window.x+window.width-1 && r.y+r.height<window.y+window.height-1
            }.minByOrNull { it.area() }
        } finally {
            contours.forEach { it.release() }; raw.release(); joined.release(); hierarchy.release(); kernel.release()
        }
    }

    @Synchronized fun observe(frame: LumaFrame, now: Long=System.nanoTime()): AutoRoiEvent {
        if(!active || (lastNs!=0L && now-lastNs<300_000_000L)) return AutoRoiEvent.None
        lastNs=now
        if(stage==Stage.REFERENCE) {
            val ref=previous ?: return AutoRoiEvent.None
            val area=search ?: return AutoRoiEvent.None
            val current=uprightGray(frame,full,960.0)
            if(ref.width!=current.width || ref.height!=current.height || motion(ref,current,area)>.02) {
                stableSince=0
                if(!referenceChanged) { referenceChanged=true; return AutoRoiEvent.ReferenceChanged }
                return AutoRoiEvent.None
            }
            referenceChanged=false
            val o=cycle.analyze(frame,now) ?: return AutoRoiEvent.None
            if(o.motion>.012 || o.pips!=null || (cycle.latest?.contrast ?: 0.0)<8) stableSince=0
            else if(stableSince==0L) stableSince=now
            else if(now-stableSince>=600_000_000L && cycle.captureClosed(now)) {
                active=false; guide=null; calibratedAutomatically=true; open=null; previous=null
                return AutoRoiEvent.Ready
            }
            return AutoRoiEvent.None
        }
        val image=uprightGray(frame,full,960.0)
        val ref=open
        if(ref!=null && (ref.width!=image.width || ref.height!=image.height)) {
            reset(); return AutoRoiEvent.None
        }
        if(stage==Stage.DICE) {
            val mat=image.mat()
            val located=try { detector.locate(mat) } finally { mat.release() }
            if(located==null) { resetStability(); guide=null; return AutoRoiEvent.None }
            val b=union(located.bounds)
            val sizes=located.bounds.map { max(it.width,it.height) }.sorted()
            val size=sizes[1]
            if(sizes.last()>sizes.first()*2 || b.width>size*5 || b.height>size*5 || located.reading.confidence<.78) {
                resetStability(); guide=null; return AutoRoiEvent.None
            }
            val old=lastBounds
            if(old==null || iou(old,b)<.82 || lastSignature!=located.reading.signature) {
                stableSince=now; lastBounds=b; lastSignature=located.reading.signature
            }
            guide=roi(expand(b,(size*.8).toInt(),image.width,image.height),image.width,image.height)
            if(now-stableSince>=800_000_000L) {
                open=image; dice=located.bounds; dieSize=size
                search=expand(b,(size*2).coerceAtLeast(20),image.width,image.height)
                previous=image; stage=Stage.LID; resetStability()
                return AutoRoiEvent.PlaceLid
            }
            return AutoRoiEvent.None
        }
        val base=open ?: return AutoRoiEvent.None
        val window=search ?: return AutoRoiEvent.None
        val old=previous; previous=image
        val candidate=lidBounds(base,image,window)
        if(candidate==null || old==null || motion(old,image,window)>.012) {
            resetStability(); return AutoRoiEvent.None
        }
        // Do not accept a rearrangement of still-visible dice as a closed lid.
        val mat=image.mat(); val crop=mat.submat(window)
        val stillOpen=try { detector.locate(crop)!=null } finally { crop.release(); mat.release() }
        if(stillOpen) { resetStability(); return AutoRoiEvent.None }
        val prior=lastBounds
        if(prior==null || iou(prior,candidate)<.82) { stableSince=now; lastBounds=candidate }
        else if(now-stableSince>=1_000_000_000L) {
            val pad=max((dieSize*.75).toInt(),(max(candidate.width,candidate.height)*.12).toInt())
            val area=expand(candidate,pad,image.width,image.height)
            val r=roi(area,image.width,image.height)
            cycle.setRoi(r); guide=r; stage=Stage.REFERENCE; resetStability()
            open=null; previous=image; search=area
            return AutoRoiEvent.Proposed
        }
        return AutoRoiEvent.None
    }
}
