package th.dicelab.research

import org.json.JSONArray
import org.json.JSONObject
import org.tensorflow.lite.Interpreter
import java.io.ByteArrayOutputStream
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import java.util.zip.ZipInputStream

/** Runs only the linear logits. The JSON model owns calibration policy and quality checks. */
class LiteCountRuntime(bytes: ByteArray): AutoCloseable {
    private val buffer=ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder()).apply {
        put(bytes); rewind()
    }
    private val interpreter=Interpreter(buffer,Interpreter.Options().setNumThreads(1))
    init {
        try {
            require(interpreter.inputTensorCount==1 && interpreter.outputTensorCount==1)
            require(interpreter.getInputTensor(0).shape().contentEquals(intArrayOf(1,Features.names.size)))
            require(interpreter.getOutputTensor(0).shape().contentEquals(intArrayOf(1,24)))
            require(interpreter.getInputTensor(0).dataType()==org.tensorflow.lite.DataType.FLOAT32)
            require(interpreter.getOutputTensor(0).dataType()==org.tensorflow.lite.DataType.FLOAT32)
        } catch(e: Exception) { interpreter.close(); throw e }
    }
    fun logits(features: DoubleArray): Array<DoubleArray> {
        require(features.size==Features.names.size && features.all { it.isFinite() })
        val output=Array(1) { FloatArray(24) }
        interpreter.run(Array(1) { FloatArray(features.size) { features[it].toFloat() } },output)
        return Array(6) { face -> DoubleArray(4) { count -> output[0][face*4+count].toDouble() } }
            .also { require(it.all { row -> row.all(Double::isFinite) }) }
    }
    override fun close() = interpreter.close()
}

/** Fixed-name, bounded in-memory package reader. No archive paths are written to disk. */
object ModelPackage {
    private const val LIMIT=5_000_000
    fun readLimited(input: InputStream): ByteArray {
        val out=ByteArrayOutputStream()
        val buf=ByteArray(8192)
        while(true) {
            val n=input.read(buf)
            if(n<0) break
            if(n==0) continue
            require(out.size()+n<=LIMIT) { "ไฟล์ใหญ่เกินไป" }
            out.write(buf,0,n)
        }
        return out.toByteArray()
    }
    fun unzip(bytes: ByteArray): Map<String,ByteArray> {
        val result=mutableMapOf<String,ByteArray>()
        ZipInputStream(bytes.inputStream()).use { zip ->
            while(true) {
                val entry=zip.nextEntry ?: break
                require(!entry.isDirectory && entry.name in setOf("model.json","model.tflite","golden.json"))
                require(entry.name !in result)
                result[entry.name]=readLimited(zip)
                zip.closeEntry()
            }
        }
        require(result.keys==setOf("model.json","model.tflite","golden.json"))
        return result
    }
    fun sha256(bytes: ByteArray): String = MessageDigest.getInstance("SHA-256")
        .digest(bytes).joinToString("") { "%02x".format(it.toInt() and 255) }
    fun checkGolden(model: CountModel, runtime: LiteCountRuntime, golden: String) {
        val fixtures=JSONArray(golden)
        require(fixtures.length() in 1..20)
        for(i in 0 until fixtures.length()) {
            val fixture=fixtures.getJSONObject(i); val x=fixture.getJSONArray("features")
            require(x.length()==Features.names.size)
            val features=DoubleArray(x.length()) { x.getDouble(it) }
            val expected=fixture.getJSONArray("count_probabilities")
            val actual=model.probabilities(runtime.logits(features))
            val reference=model.reference(features)
            require(expected.length()==6)
            for(face in 0..5) {
                val row=expected.getJSONArray(face); require(row.length()==4)
                for(count in 0..3) {
                    require(kotlin.math.abs(actual[face].countProbabilities[count]-row.getDouble(count))<0.001)
                    require(kotlin.math.abs(reference[face].countProbabilities[count]-row.getDouble(count))<0.001)
                }
            }
        }
    }
}
