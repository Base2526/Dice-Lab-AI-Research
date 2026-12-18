package th.dicelab.research

import androidx.room.*

@Entity(tableName="rounds")
data class RoundRecord(
    @PrimaryKey val id: String,
    val session: String,
    val indexInSession: Int,
    val startedNs: Long,
    val stoppedNs: Long,
    val lockedNs: Long,
    val revealedNs: Long? = null,
    val featuresJson: String,
    val featureVersion: String = Features.VERSION,
    val selectedNumber: Int? = null,
    val hypothesisNumber: Int = 4,
    val probability: Double? = null,
    val countProbJson: String? = null,
    val modelVersion: String = "none",
    val qualityOk: Boolean,
    val status: String,
    val truthJson: String? = null,
    val demo: Boolean = false,
    val mediaPrefix: String? = null,
    @ColumnInfo(defaultValue="'{}'") val environmentJson: String = "{}",
    @ColumnInfo(defaultValue="'[]'") val auditJson: String = "[]"
)

@Dao
interface RoundDao {
    @Insert(onConflict=OnConflictStrategy.ABORT) suspend fun insert(round: RoundRecord)
    @Update suspend fun update(round: RoundRecord)
    @Query("SELECT * FROM rounds ORDER BY startedNs DESC") suspend fun all(): List<RoundRecord>
    @Query("SELECT * FROM rounds WHERE session=:session ORDER BY indexInSession") suspend fun inSession(session: String): List<RoundRecord>
    @Query("DELETE FROM rounds WHERE session=:session") suspend fun deleteSession(session: String)
    @Query("DELETE FROM rounds") suspend fun clear()
}
@Database(entities=[RoundRecord::class], version=3, exportSchema=false)
abstract class LabDatabase : RoomDatabase() {
    abstract fun rounds(): RoundDao
}


val MIGRATION_1_2=object : androidx.room.migration.Migration(1,2) {
    override fun migrate(db: androidx.sqlite.db.SupportSQLiteDatabase) {
        db.execSQL("ALTER TABLE rounds ADD COLUMN environmentJson TEXT NOT NULL DEFAULT '{}'")
    }
}

val MIGRATION_2_3=object : androidx.room.migration.Migration(2,3) {
    override fun migrate(db: androidx.sqlite.db.SupportSQLiteDatabase) {
        db.execSQL("ALTER TABLE rounds ADD COLUMN auditJson TEXT NOT NULL DEFAULT '[]'")
    }
}
