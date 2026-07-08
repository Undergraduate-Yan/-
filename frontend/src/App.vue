<template>
  <div class="app-shell">
    <aside class="sidebar">
      <div class="brand">
        <div class="brand-mark">YOLO</div>
        <div>
          <strong>水面垃圾检测</strong>
          <span>公开数据集场景版</span>
        </div>
      </div>
      <nav>
        <button v-for="item in navItems" :key="item.key" :class="{ active: activeTab === item.key }" @click="activeTab = item.key">
          <el-icon><component :is="item.icon" /></el-icon>
          <span>{{ item.label }}</span>
        </button>
      </nav>
    </aside>

    <main class="workspace" :class="{ 'detect-workspace': activeTab === 'detect' }">
      <header class="topbar" :class="{ 'detect-topbar': activeTab === 'detect' }">
        <div>
          <h1>{{ currentTitle }}</h1>
          <p>{{ currentSubtitle }}</p>
          <div v-if="activeTab === 'detect'" class="topbar-chips">
            <span>海洋垃圾智能检测</span>
            <span>YOLO 推理</span>
            <span>批量可视化</span>
          </div>
        </div>
        <div class="topbar-actions">
          <el-button :icon="Refresh" @click="refreshAll">刷新</el-button>
          <el-tag :type="healthOk ? 'success' : 'danger'" effect="dark">{{ healthOk ? 'API 在线' : 'API 离线' }}</el-tag>
        </div>
      </header>

      <section v-if="activeTab === 'dashboard'" class="content-grid">
        <div class="metric" v-for="metric in metrics" :key="metric.label">
          <span>{{ metric.label }}</span>
          <strong>{{ metric.value }}</strong>
        </div>
        <div class="panel wide">
          <div class="panel-title">
            <h2>最近检测</h2>
            <el-button text :icon="Refresh" @click="fetchJobs">刷新</el-button>
          </div>
          <el-table :data="imageJobs" height="360" empty-text="暂无图片检测记录">
            <el-table-column prop="id" label="ID" width="72" />
            <el-table-column prop="model_name" label="模型" width="140" />
            <el-table-column label="目标数" width="100">
              <template #default="{ row }">{{ row.detections?.length || 0 }}</template>
            </el-table-column>
            <el-table-column label="耗时">
              <template #default="{ row }">{{ formatMs(row.elapsed_ms) }}</template>
            </el-table-column>
            <el-table-column prop="created_at" label="时间" width="190" />
          </el-table>
        </div>
      </section>

      <section v-if="activeTab === 'detect'" class="detect-layout">
        <div class="panel detect-control-panel">
          <div class="panel-title">
            <h2>检测参数</h2>
          </div>
          <el-form label-position="top">
            <el-form-item label="模型">
              <el-select v-model="selectedModelPath" clearable placeholder="自动选择 models 目录模型">
                <el-option v-for="model in discoveredModels" :key="model.path" :label="model.name" :value="model.path" />
              </el-select>
            </el-form-item>
            <el-form-item label="置信度">
              <el-slider v-model="conf" :min="0.05" :max="0.9" :step="0.05" />
            </el-form-item>
            <el-form-item label="NMS IoU">
              <el-slider v-model="iou" :min="0.1" :max="0.9" :step="0.05" />
            </el-form-item>
          </el-form>
        </div>

        <div class="panel upload-panel detect-card">
          <div class="panel-title">
            <h2>图片检测</h2>
            <el-tag type="success">image only</el-tag>
          </div>
          <div class="upload-drop">
            <input ref="imageInput" type="file" accept="image/*" @change="event => imageFile = event.target.files?.[0]" />
            <span>{{ imageFile?.name || '选择一张水面图像进行检测' }}</span>
          </div>
          <el-button type="primary" :icon="UploadFilled" :loading="imageLoading" @click="submitImage">上传检测</el-button>
          <div class="result-frame" :class="{ empty: !latestImageUrl }">
            <el-image
              v-if="latestImageUrl"
              ref="resultImage"
              :src="latestImageUrl"
              :preview-src-list="[latestImageUrl]"
              preview-teleported
              :zoom-rate="1.25"
              :min-scale="0.2"
              :max-scale="8"
              fit="contain"
              class="preview"
            />
            <button v-if="latestImageUrl" class="fullscreen-btn" type="button" title="全屏缩放查看" @click="openImagePreview">
              <el-icon><FullScreen /></el-icon>
            </button>
            <div v-else class="result-placeholder">
              <el-icon><Picture /></el-icon>
              <span>检测结果将在这里显示</span>
            </div>
          </div>
        </div>

        <div class="panel upload-panel zip-card wide">
          <div class="panel-title">
            <h2>压缩包检测</h2>
            <el-tag type="primary">ZIP</el-tag>
          </div>
          <div class="zip-workbench">
            <div class="zip-controls">
              <div class="upload-drop zip-drop">
                <input
                  ref="zipInput"
                  type="file"
                  accept=".zip,application/zip,application/x-zip-compressed"
                  @change="event => zipFile = event.target.files?.[0]"
                />
                <span>{{ zipFile?.name || '选择一个包含图片的 ZIP 压缩包' }}</span>
              </div>
              <div class="zip-actions">
                <el-button type="primary" :icon="UploadFilled" :loading="zipUploading" @click="submitZip">
                  上传压缩包检测
                </el-button>
                <el-button v-if="zipReadyToDownload" :icon="Download" @click="downloadZipResult">
                  下载结果 ZIP
                </el-button>
              </div>

              <div v-if="zipUploading || zipUploadProgress > 0" class="progress-row">
                <div class="progress-label">
                  <span>上传进度</span>
                  <strong>{{ zipUploadProgress }}%</strong>
                </div>
                <el-progress :percentage="zipUploadProgress" :stroke-width="12" />
              </div>

              <div v-if="zipStatus" class="progress-row">
                <div class="progress-label">
                  <span>已检测 {{ zipProcessed }} / 总图片数量 {{ zipTotal }}</span>
                  <div class="zip-progress-actions">
                    <el-tag :type="zipStatusTag">{{ zipStatusLabel }}</el-tag>
                    <el-button
                      v-if="zipCanTogglePause"
                      size="small"
                      :loading="zipPauseLoading"
                      @click="toggleZipPause"
                    >
                      <el-icon><component :is="zipPauseButtonIcon" /></el-icon>
                      <span>{{ zipPauseButtonLabel }}</span>
                    </el-button>
                  </div>
                </div>
                <el-progress :percentage="zipDetectionProgress" :stroke-width="12" :status="zipProgressStatus" />
              </div>

              <el-alert
                v-if="zipStatus?.message"
                :type="zipStatus.status === 'failed' ? 'error' : 'info'"
                :title="zipStatus.message"
                show-icon
                :closable="false"
              />

              <div v-if="zipStatus?.skipped_files?.length" class="skip-list">
                <strong>已跳过非图片文件 {{ zipStatus.skipped_files.length }} 个</strong>
                <div>
                  <span v-for="file in zipStatus.skipped_files" :key="file">{{ file }}</span>
                </div>
              </div>

              <div class="zip-playback-controls">
                <div class="zip-playback-title">
                  <strong>检测与演示速度</strong>
                  <span>{{ zipVisualPaused ? '已暂停' : '播放中' }}</span>
                </div>
                <div class="zip-speed-control">
                  <div class="zip-speed-label">
                    <span>速度倍率</span>
                    <strong>{{ formatSpeed(zipPlaybackSpeed) }}</strong>
                  </div>
                  <el-slider v-model="zipPlaybackSpeed" :min="0.5" :max="1" :step="0.05" />
                </div>
              </div>
            </div>

            <div class="zip-visual">
              <div class="zip-visual-title">
                <span>图片检测过程可视化</span>
                <strong v-if="zipVisualPreview">{{ zipVisualPreview.name }}</strong>
              </div>
              <div class="zip-stage" :class="{ empty: !zipVisualPreview }">
                <template v-if="zipVisualPreview">
                  <div class="zip-stage-image">
                    <img
                      v-if="zipVisualPrevious"
                      :key="zipVisualPrevious.key || zipVisualPrevious.displayUrl"
                      :src="zipVisualPrevious.displayUrl"
                      :alt="zipVisualPrevious.name"
                      class="zip-smooth-image leaving"
                      loading="eager"
                      decoding="async"
                    />
                    <img
                      :key="zipVisualPreview.key || zipVisualPreview.displayUrl"
                      :src="zipVisualPreview.displayUrl"
                      :alt="zipVisualPreview.name"
                      class="zip-smooth-image active"
                      loading="eager"
                      decoding="async"
                      fetchpriority="high"
                      @click="openZipVisualPreview"
                    />
                    <button class="fullscreen-btn zip-fullscreen-btn" type="button" title="全屏缩放查看" @click="openZipVisualPreview">
                      <el-icon><FullScreen /></el-icon>
                    </button>
                    <button
                      class="zip-nav-btn zip-nav-prev"
                      type="button"
                      title="上一张"
                      :disabled="!canZipNavigatePrev"
                      @click.stop="goZipVisualByOffset(-1)"
                    >
                      <el-icon><ArrowLeft /></el-icon>
                    </button>
                    <button
                      class="zip-nav-btn zip-nav-next"
                      type="button"
                      title="下一张"
                      :disabled="!canZipNavigateNext"
                      @click.stop="goZipVisualByOffset(1)"
                    >
                      <el-icon><ArrowRight /></el-icon>
                    </button>
                    <span class="zip-stage-badge" :class="zipVisualPreview.status">
                      {{ zipVisualPreview.statusLabel }}
                    </span>
                  </div>
                </template>
                <div v-else class="result-placeholder">
                  <el-icon><Picture /></el-icon>
                  <span>上传 ZIP 后逐张显示检测过程</span>
                </div>
              </div>
              <div v-if="zipPreviewItems.length" class="zip-strip">
                <button
                  v-for="item in zipPreviewItems"
                  :key="item.name"
                  type="button"
                  class="zip-thumb"
                  :class="{ active: item.name === zipVisualPreview?.name, disabled: !item.isCompleted, pending: !item.thumbUrl }"
                  :disabled="!item.isCompleted"
                  @click="selectZipCompletedItem(item)"
                >
                  <img
                    v-if="item.thumbUrl"
                    :src="item.thumbUrl"
                    :alt="item.name"
                    loading="lazy"
                    decoding="async"
                    fetchpriority="low"
                  />
                  <span>{{ item.index }}</span>
                </button>
              </div>
            </div>
          </div>
        </div>

        <div class="panel wide detect-results-panel">
          <div class="panel-title">
            <h2>检测目标</h2>
          </div>
          <el-table :data="latestDetections" height="260" empty-text="暂无目标">
            <el-table-column prop="class_name" label="类别" />
            <el-table-column label="置信度">
              <template #default="{ row }">{{ row.confidence.toFixed(3) }}</template>
            </el-table-column>
            <el-table-column label="坐标">
              <template #default="{ row }">{{ bboxText(row) }}</template>
            </el-table-column>
          </el-table>
        </div>
      </section>

      <section v-if="activeTab === 'models'" class="content-grid">
        <div class="panel wide">
          <div class="panel-title">
            <h2>已发现模型</h2>
            <el-button text :icon="Refresh" @click="fetchModels">刷新</el-button>
          </div>
          <el-table :data="discoveredModels" empty-text="models 目录暂无模型">
            <el-table-column prop="name" label="名称" width="180" />
            <el-table-column prop="type" label="格式" width="90" />
            <el-table-column prop="path" label="路径" />
          </el-table>
        </div>
        <div class="panel wide">
          <div class="panel-title">
            <h2>8GB 训练参数</h2>
          </div>
          <el-table :data="trainingProfiles">
            <el-table-column prop="name" label="Profile" width="180" />
            <el-table-column prop="model" label="模型" />
            <el-table-column prop="imgsz" label="imgsz" />
            <el-table-column prop="batch" label="batch" />
            <el-table-column prop="epochs" label="epochs" />
          </el-table>
        </div>
      </section>

      <section v-if="activeTab === 'datasets'" class="content-grid">
        <div class="panel wide">
          <div class="panel-title">
            <h2>公开数据源</h2>
            <el-button text :icon="Refresh" @click="fetchSources">刷新</el-button>
          </div>
          <el-table :data="sources" height="520" empty-text="暂无数据源">
            <el-table-column prop="source_id" label="ID" width="160" />
            <el-table-column prop="name" label="名称" width="260" />
            <el-table-column prop="target_class" label="目标类" width="150" />
            <el-table-column prop="role" label="用途" width="240" />
            <el-table-column prop="notes" label="备注" width="360" show-overflow-tooltip />
            <el-table-column label="链接">
              <template #default="{ row }">
                <a :href="row.url" target="_blank" rel="noreferrer">{{ row.url }}</a>
              </template>
            </el-table-column>
          </el-table>
        </div>
      </section>
    </main>
  </div>

  <teleport to="body">
    <div
      v-if="zipVisualFullscreen"
      class="zip-live-viewer"
      @click.self="closeZipVisualPreview"
      @wheel.prevent="handleZipViewerWheel"
    >
      <div class="zip-live-viewer-bar">
        <div>
          <span>ZIP 检测演示</span>
          <strong>{{ zipVisualPreview?.name }}</strong>
        </div>
        <div class="zip-live-viewer-actions">
          <button type="button" title="上一张" :disabled="!canZipNavigatePrev" @click.stop="goZipVisualByOffset(-1)">
            <el-icon><ArrowLeft /></el-icon>
          </button>
          <button type="button" title="下一张" :disabled="!canZipNavigateNext" @click.stop="goZipVisualByOffset(1)">
            <el-icon><ArrowRight /></el-icon>
          </button>
          <button type="button" title="缩小" @click.stop="zoomZipViewer(-0.2)">
            <el-icon><ZoomOut /></el-icon>
          </button>
          <button type="button" title="重置" @click.stop="resetZipViewerTransform">
            <el-icon><Refresh /></el-icon>
          </button>
          <button type="button" title="放大" @click.stop="zoomZipViewer(0.2)">
            <el-icon><ZoomIn /></el-icon>
          </button>
          <button type="button" title="关闭" @click.stop="closeZipVisualPreview">
            <el-icon><Close /></el-icon>
          </button>
        </div>
      </div>
      <div
        class="zip-live-viewer-stage"
        :class="{ dragging: zipViewerDragging }"
        @mousedown="startZipViewerDrag"
        @dblclick="resetZipViewerTransform"
      >
        <img
          v-if="zipVisualPrevious"
          :key="`viewer-prev-${zipVisualPrevious.key || zipVisualPrevious.displayUrl}`"
          :src="zipVisualPrevious.displayUrl"
          :alt="zipVisualPrevious.name"
          class="zip-viewer-image leaving"
          :style="zipViewerImageStyle"
          loading="eager"
          decoding="async"
          draggable="false"
        />
        <img
          v-if="zipVisualPreview"
          :key="`viewer-current-${zipVisualPreview.key || zipVisualPreview.displayUrl}`"
          :src="zipVisualPreview.displayUrl"
          :alt="zipVisualPreview.name"
          class="zip-viewer-image active"
          :style="zipViewerImageStyle"
          loading="eager"
          decoding="async"
          fetchpriority="high"
          draggable="false"
        />
        <span v-if="zipVisualPreview" class="zip-stage-badge zip-viewer-badge" :class="zipVisualPreview.status">
          {{ zipVisualPreview.statusLabel }}
        </span>
      </div>
    </div>
  </teleport>
</template>

<script setup>
import axios from 'axios'
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import {
  ArrowLeft,
  ArrowRight,
  Close,
  DataAnalysis,
  Download,
  FolderOpened,
  FullScreen,
  Picture,
  Refresh,
  ZoomIn,
  ZoomOut,
  VideoPause,
  VideoPlay,
  UploadFilled,
  Cpu
} from '@element-plus/icons-vue'
import { ElMessage } from 'element-plus'

const api = axios.create({ baseURL: import.meta.env.VITE_API_BASE || '' })

const activeTab = ref('dashboard')
const healthOk = ref(false)
const stats = ref({})
const jobs = ref([])
const sources = ref([])
const discoveredModels = ref([])
const selectedModelPath = ref('')
const conf = ref(0.25)
const iou = ref(0.45)
const imageFile = ref(null)
const zipFile = ref(null)
const imageLoading = ref(false)
const zipUploading = ref(false)
const zipUploadProgress = ref(0)
const zipStatus = ref(null)
const zipVisualQueue = ref([])
const zipVisualCurrent = ref(null)
const zipVisualPrevious = ref(null)
const zipVisualPaused = ref(false)
const zipVisualFullscreen = ref(false)
const zipViewerScale = ref(1)
const zipViewerOffset = ref({ x: 0, y: 0 })
const zipViewerDragging = ref(false)
const zipPlaybackSpeed = ref(1)
const zipPauseLoading = ref(false)
const latestJob = ref(null)
const resultImage = ref(null)
let zipPollTimer = null
let zipVisualTimer = null
let zipVisualFadeTimer = null
let zipVisualLoading = false
let zipVisualRunId = 0
let zipViewerDragStart = null
let zipDetectionStartAt = 0
let zipDetectionPauseStartedAt = 0
let zipDetectionPausedMs = 0
let zipVisualAccountedElapsedMs = 0
let zipVisualTimerRunId = 0
let zipVisualFrameStartedAt = 0
let zipSpeedSyncTimer = null
let zipSpeedSyncRunId = 0
const zipVisualSeen = new Set()
const zipImageCache = new Set()
const zipImagePreloadPromises = new Map()
const ZIP_VISUAL_BASE_GROUP_MS = 650
const ZIP_VISUAL_MIN_GROUP_MS = 360
const ZIP_VISUAL_MAX_GROUP_MS = 1300
const ZIP_VISUAL_PREFETCH_LIMIT = 8
const ZIP_VISUAL_LOAD_GRACE_MS = 180

const navItems = [
  { key: 'dashboard', label: '仪表盘', icon: DataAnalysis },
  { key: 'detect', label: '检测', icon: Picture },
  { key: 'models', label: '模型', icon: Cpu },
  { key: 'datasets', label: '数据源', icon: FolderOpened }
]

const titleMap = {
  dashboard: ['仪表盘', '检测任务、目标数量和最近结果'],
  detect: ['图片检测', 'YOLO 推理、可视化检测框和全屏细节查看'],
  models: ['模型管理', 'models 目录、训练配置和导出模型'],
  datasets: ['公开数据源', '水面航拍场景与两类标签设计']
}

const trainingProfiles = [
  { name: 'nano', model: 'yolo11n.pt', imgsz: 1024, batch: 8, epochs: 100 },
  { name: 'small', model: 'yolo11s.pt', imgsz: 1024, batch: 4, epochs: 150 },
  { name: 'small_1280', model: 'yolo11s.pt', imgsz: 1280, batch: 2, epochs: 150 },
  { name: 'medium_experimental', model: 'yolo11m.pt', imgsz: 1024, batch: 2, epochs: 150 }
]

const currentTitle = computed(() => titleMap[activeTab.value][0])
const currentSubtitle = computed(() => titleMap[activeTab.value][1])
const latestDetections = computed(() => latestJob.value?.detections || [])
const imageJobs = computed(() => jobs.value.filter(job => job.job_type === 'image'))
const latestImageUrl = computed(() => latestJob.value?.job_type === 'image' ? mediaUrl(latestJob.value.output_path) : '')
const zipProcessed = computed(() => zipStatus.value?.processed_images || 0)
const zipTotal = computed(() => zipStatus.value?.total_images || 0)
const zipDetectionProgress = computed(() => {
  if (!zipTotal.value) return 0
  return Math.min(100, Math.round((zipProcessed.value / zipTotal.value) * 100))
})
const zipReadyToDownload = computed(() => zipStatus.value?.status === 'completed' && zipStatus.value?.download_url)
const zipDetectionPauseActive = computed(() => Boolean(zipStatus.value?.pause_requested || zipStatus.value?.paused))
const zipAutoPlaybackPaused = computed(() => zipVisualPaused.value || zipDetectionPauseActive.value)
const zipCanTogglePause = computed(() => {
  if (!zipStatus.value?.task_id) return false
  if (zipVisualPaused.value && !zipDetectionPauseActive.value) return true
  return !['completed', 'failed'].includes(zipStatus.value.status)
})
const zipPauseButtonLabel = computed(() => {
  if (zipDetectionPauseActive.value) return '继续检测'
  if (zipVisualPaused.value) return '继续播放'
  return '暂停检测'
})
const zipPauseButtonIcon = computed(() => zipDetectionPauseActive.value || zipVisualPaused.value ? VideoPlay : VideoPause)
const zipPreviewItems = computed(() => {
  const labels = {
    completed: '检测完成',
    running: '检测中',
    queued: '等待检测'
  }
  return (zipStatus.value?.preview_items || []).map((item, index) => ({
    ...item,
    index: index + 1,
    isCompleted: item.status === 'completed' && Boolean(item.result_url),
    displayUrl: item.status === 'completed' && item.result_url ? item.result_url : item.source_url,
    thumbUrl: item.status === 'completed' && item.result_url
      ? item.result_url
      : item.status === 'running'
        ? item.source_url
        : '',
    statusLabel: labels[item.status] || '等待检测'
  })).filter(item => item.displayUrl)
})
const zipCompletedItems = computed(() => zipPreviewItems.value.filter(item => item.isCompleted))
const zipCurrentPreview = computed(() => {
  const items = zipPreviewItems.value
  if (!items.length) return null
  const current = items.find(item => item.name === zipStatus.value?.current_image)
  if (current) return current
  return [...items].reverse().find(item => item.status === 'completed') || items[0]
})
const zipVisualPreview = computed(() => zipVisualCurrent.value || zipCurrentPreview.value)
const zipCurrentCompletedIndex = computed(() => {
  if (!zipVisualPreview.value?.name) return -1
  return zipCompletedItems.value.findIndex(item => item.name === zipVisualPreview.value.name)
})
const zipNavigationIndex = computed(() => {
  return zipCurrentCompletedIndex.value >= 0 ? zipCurrentCompletedIndex.value : zipCompletedItems.value.length
})
const canZipNavigatePrev = computed(() => zipCompletedItems.value.length > 0 && zipNavigationIndex.value > 0)
const canZipNavigateNext = computed(() => {
  return zipCurrentCompletedIndex.value >= 0 && zipCurrentCompletedIndex.value < zipCompletedItems.value.length - 1
})
const zipViewerImageStyle = computed(() => ({
  transform: `translate3d(${zipViewerOffset.value.x}px, ${zipViewerOffset.value.y}px, 0) scale(${zipViewerScale.value})`
}))
const zipStatusLabel = computed(() => {
  const labels = {
    queued: '排队中',
    running: '检测中',
    completed: '已完成',
    failed: '失败'
  }
  if (zipStatus.value?.status === 'completed' || zipStatus.value?.status === 'failed') {
    return labels[zipStatus.value.status]
  }
  if (zipStatus.value?.paused) return '已暂停'
  if (zipStatus.value?.pause_requested) return '暂停中'
  return labels[zipStatus.value?.status] || '未开始'
})
const zipStatusTag = computed(() => {
  if (zipStatus.value?.status === 'completed') return 'success'
  if (zipStatus.value?.status === 'failed') return 'danger'
  if (zipStatus.value?.pause_requested || zipStatus.value?.paused) return 'info'
  return 'warning'
})
const zipProgressStatus = computed(() => {
  if (zipStatus.value?.status === 'completed') return 'success'
  if (zipStatus.value?.status === 'failed') return 'exception'
  return ''
})
const metrics = computed(() => [
  { label: '图片任务', value: stats.value.images || 0 },
  { label: '最近目标', value: latestDetections.value.length || 0 },
  { label: '垃圾目标', value: stats.value.trash_detections || 0 },
  { label: '非垃圾目标', value: stats.value.non_trash_detections || 0 }
])

function mediaUrl(path) {
  if (!path) return ''
  const normalized = path.replaceAll('\\', '/')
  if (normalized.includes('/backend/outputs/')) {
    return '/media/outputs/' + normalized.split('/backend/outputs/')[1]
  }
  if (normalized.includes('/backend/uploads/')) {
    return '/media/uploads/' + normalized.split('/backend/uploads/')[1]
  }
  return normalized
}

function formatMs(ms) {
  if (!ms) return '0 ms'
  return ms > 1000 ? `${(ms / 1000).toFixed(2)} s` : `${Math.round(ms)} ms`
}

function formatSpeed(value) {
  return `${Number(value).toFixed(1)}x`
}

function bboxText(row) {
  return [row.x1, row.y1, row.x2, row.y2].map(value => Math.round(value)).join(', ')
}

async function fetchHealth() {
  try {
    await api.get('/api/health')
    healthOk.value = true
  } catch {
    healthOk.value = false
  }
}

async function fetchStats() {
  const { data } = await api.get('/api/stats')
  stats.value = data
}

async function fetchJobs() {
  const { data } = await api.get('/api/detect/jobs')
  jobs.value = data
  if (!latestJob.value || latestJob.value.job_type !== 'image') {
    latestJob.value = data.find(job => job.job_type === 'image') || null
  }
}

async function fetchSources() {
  const { data } = await api.get('/api/datasets/sources')
  sources.value = data
}

async function fetchModels() {
  const { data } = await api.get('/api/models/discovered')
  discoveredModels.value = data
  const hasSelectedModel = data.some(model => model.path === selectedModelPath.value)
  if (!hasSelectedModel) selectedModelPath.value = data[0]?.path || ''
}

async function refreshAll() {
  await Promise.all([fetchHealth(), fetchStats(), fetchJobs(), fetchSources(), fetchModels()])
}

function appendParams(form) {
  form.append('conf', String(conf.value))
  form.append('iou', String(iou.value))
  if (selectedModelPath.value) form.append('model_path', selectedModelPath.value)
}

function openImagePreview() {
  resultImage.value?.showPreview?.()
}

function openZipVisualPreview() {
  if (!zipVisualPreview.value?.displayUrl) return
  resetZipViewerTransform()
  zipVisualFullscreen.value = true
}

function closeZipVisualPreview() {
  zipVisualFullscreen.value = false
  stopZipViewerDrag()
}

function resetZipViewerTransform() {
  zipViewerScale.value = 1
  zipViewerOffset.value = { x: 0, y: 0 }
}

function zoomZipViewer(delta) {
  const nextScale = Math.min(6, Math.max(0.4, Number((zipViewerScale.value + delta).toFixed(2))))
  zipViewerScale.value = nextScale
  if (nextScale <= 1) zipViewerOffset.value = { x: 0, y: 0 }
}

function handleZipViewerWheel(event) {
  zoomZipViewer(event.deltaY > 0 ? -0.15 : 0.15)
}

function startZipViewerDrag(event) {
  if (zipViewerScale.value <= 1) return
  zipViewerDragging.value = true
  zipViewerDragStart = {
    x: event.clientX,
    y: event.clientY,
    offsetX: zipViewerOffset.value.x,
    offsetY: zipViewerOffset.value.y
  }
}

function moveZipViewerDrag(event) {
  if (!zipViewerDragging.value || !zipViewerDragStart) return
  zipViewerOffset.value = {
    x: zipViewerDragStart.offsetX + event.clientX - zipViewerDragStart.x,
    y: zipViewerDragStart.offsetY + event.clientY - zipViewerDragStart.y
  }
}

function stopZipViewerDrag() {
  zipViewerDragging.value = false
  zipViewerDragStart = null
}

function handleZipViewerKeydown(event) {
  if (!zipVisualFullscreen.value) return
  if (event.key === 'Escape') {
    closeZipVisualPreview()
    return
  }
  if (event.key === 'ArrowLeft') {
    event.preventDefault()
    goZipVisualByOffset(-1)
  }
  if (event.key === 'ArrowRight') {
    event.preventDefault()
    goZipVisualByOffset(1)
  }
}

function selectZipCompletedItem(item) {
  if (!item?.isCompleted) return
  zipVisualPaused.value = true
  pauseZipVisualPlayback()
  resetZipViewerTransform()
  showZipVisualFrame(makeZipVisualFrame(item, item.index - 1, 'result', 0))
}

function goZipVisualByOffset(offset) {
  const items = zipCompletedItems.value
  if (!items.length) return
  const currentIndex = zipCurrentCompletedIndex.value
  const targetIndex = currentIndex >= 0
    ? currentIndex + offset
    : offset < 0
      ? items.length - 1
      : 0
  if (targetIndex < 0 || targetIndex >= items.length) return
  selectZipCompletedItem(items[targetIndex])
}

function stopZipPolling() {
  if (zipPollTimer) {
    window.clearInterval(zipPollTimer)
    zipPollTimer = null
  }
}

function getZipActiveElapsedMs() {
  if (!zipDetectionStartAt) return 0
  const now = performance.now()
  const activePauseMs = zipDetectionPauseStartedAt ? now - zipDetectionPauseStartedAt : 0
  return Math.max(0, now - zipDetectionStartAt - zipDetectionPausedMs - activePauseMs)
}

function startZipDetectionClock() {
  zipDetectionStartAt = performance.now()
  zipDetectionPauseStartedAt = 0
  zipDetectionPausedMs = 0
  zipVisualAccountedElapsedMs = 0
}

function resetZipDetectionClock() {
  zipDetectionStartAt = 0
  zipDetectionPauseStartedAt = 0
  zipDetectionPausedMs = 0
  zipVisualAccountedElapsedMs = 0
}

function clampZipPlaybackSpeed(value) {
  return Math.min(1, Math.max(0.5, Number(value) || 1))
}

function syncZipDetectionPauseClock(paused) {
  if (!zipDetectionStartAt) return
  const now = performance.now()
  if (paused && !zipDetectionPauseStartedAt) {
    zipDetectionPauseStartedAt = now
  }
  if (!paused && zipDetectionPauseStartedAt) {
    zipDetectionPausedMs += now - zipDetectionPauseStartedAt
    zipDetectionPauseStartedAt = 0
  }
}

function pauseZipVisualPlayback() {
  if (zipVisualTimer) {
    window.clearTimeout(zipVisualTimer)
    zipVisualTimer = null
  }
  zipVisualTimerRunId = 0
  zipVisualFrameStartedAt = 0
  if (zipVisualFadeTimer) {
    window.clearTimeout(zipVisualFadeTimer)
    zipVisualFadeTimer = null
  }
  zipVisualPrevious.value = null
}

function stopZipVisualPlayback() {
  zipVisualRunId += 1
  zipVisualLoading = false
  pauseZipVisualPlayback()
}

function resetZipVisualPlayback() {
  stopZipVisualPlayback()
  zipVisualQueue.value = []
  zipVisualCurrent.value = null
  zipVisualPrevious.value = null
  zipVisualPaused.value = false
  zipVisualFullscreen.value = false
  zipVisualSeen.clear()
  resetZipDetectionClock()
  resetZipViewerTransform()
}

function makeZipVisualFrame(item, index, phase, groupDurationMs = 600) {
  const isResult = phase === 'result'
  return {
    key: `${item.name}:${phase}`,
    name: item.name,
    index: index + 1,
    phase,
    groupDurationMs,
    status: isResult ? 'completed' : 'source',
    statusLabel: isResult ? '检测完成图像' : '未检测图像',
    displayUrl: isResult ? item.result_url : item.source_url,
  }
}

function getZipFrameDuration(frame) {
  const phaseShare = frame.phase === 'source' ? 1 / 3 : 2 / 3
  return Math.max(120, Math.round(((frame.groupDurationMs || 600) * phaseShare) / clampZipPlaybackSpeed(zipPlaybackSpeed.value)))
}

function getZipGroupDuration(newGroupCount = 1) {
  const queuedGroups = Math.ceil(zipVisualQueue.value.length / 2) + newGroupCount
  const catchUpFactor = queuedGroups <= 2 ? 1 : Math.min(2.4, 1 + (queuedGroups - 2) * 0.28)
  return Math.round(Math.min(ZIP_VISUAL_MAX_GROUP_MS, Math.max(ZIP_VISUAL_MIN_GROUP_MS, ZIP_VISUAL_BASE_GROUP_MS / catchUpFactor)))
}

function preloadZipImage(src) {
  if (!src || zipImageCache.has(src)) return Promise.resolve()
  if (zipImagePreloadPromises.has(src)) return zipImagePreloadPromises.get(src)
  const promise = new Promise(resolve => {
    const image = new Image()
    const finish = loaded => {
      if (loaded) zipImageCache.add(src)
      zipImagePreloadPromises.delete(src)
      resolve(loaded)
    }
    image.onload = async () => {
      try {
        await image.decode?.()
      } catch {
        // The browser may already have decoded the image by the time onload fires.
      }
      finish(true)
    }
    image.onerror = () => finish(false)
    image.onabort = () => finish(false)
    image.decoding = 'async'
    image.src = src
  })
  zipImagePreloadPromises.set(src, promise)
  return promise
}

function warmZipVisualFrames(frames = []) {
  const urls = [...new Set(frames.map(frame => frame.displayUrl).filter(Boolean))]
  urls.slice(0, ZIP_VISUAL_PREFETCH_LIMIT).forEach(src => {
    void preloadZipImage(src)
  })
}

function warmZipStatusImages(items = [], currentImage = '') {
  const urls = []
  items.forEach(item => {
    if (item.name === currentImage && item.source_url) urls.push(item.source_url)
    if (item.status === 'running' && item.source_url) urls.push(item.source_url)
    if (item.status === 'completed') {
      if (item.result_url) urls.push(item.result_url)
      if (item.source_url) urls.push(item.source_url)
    }
  })
  ;[...new Set(urls)].slice(0, ZIP_VISUAL_PREFETCH_LIMIT).forEach(src => {
    void preloadZipImage(src)
  })
}

function waitForZipImageReady(src) {
  if (!src || zipImageCache.has(src)) return Promise.resolve()
  return Promise.race([
    preloadZipImage(src),
    new Promise(resolve => window.setTimeout(resolve, ZIP_VISUAL_LOAD_GRACE_MS))
  ])
}

function showZipVisualFrame(frame) {
  if (zipVisualFadeTimer) {
    window.clearTimeout(zipVisualFadeTimer)
    zipVisualFadeTimer = null
  }
  zipVisualPrevious.value = zipVisualCurrent.value
  zipVisualCurrent.value = frame
  if (zipVisualPrevious.value) {
    zipVisualFadeTimer = window.setTimeout(() => {
      zipVisualPrevious.value = null
      zipVisualFadeTimer = null
    }, 180)
  }
}

function scheduleZipVisualFrameAdvance(runId, frame, delayMs = getZipFrameDuration(frame)) {
  zipVisualTimerRunId = runId
  zipVisualFrameStartedAt = performance.now()
  zipVisualTimer = window.setTimeout(() => {
    if (runId !== zipVisualRunId) return
    zipVisualTimer = null
    zipVisualTimerRunId = 0
    zipVisualFrameStartedAt = 0
    playNextZipVisualFrame()
  }, delayMs)
}

function rescheduleZipVisualFrameAdvance() {
  if (!zipVisualTimer || !zipVisualCurrent.value || zipAutoPlaybackPaused.value) return
  const elapsed = performance.now() - zipVisualFrameStartedAt
  const nextDuration = getZipFrameDuration(zipVisualCurrent.value)
  const remaining = Math.max(60, nextDuration - elapsed)
  window.clearTimeout(zipVisualTimer)
  zipVisualTimer = null
  scheduleZipVisualFrameAdvance(zipVisualTimerRunId || zipVisualRunId, zipVisualCurrent.value, remaining)
}

async function playNextZipVisualFrame() {
  if (zipAutoPlaybackPaused.value || zipVisualTimer || zipVisualLoading || !zipVisualQueue.value.length) return
  const runId = zipVisualRunId
  const [nextFrame, ...restFrames] = zipVisualQueue.value
  zipVisualQueue.value = restFrames
  zipVisualLoading = true
  await waitForZipImageReady(nextFrame.displayUrl)
  if (runId !== zipVisualRunId) {
    zipVisualLoading = false
    return
  }
  zipVisualLoading = false
  if (zipAutoPlaybackPaused.value) {
    zipVisualQueue.value = [nextFrame, ...zipVisualQueue.value]
    return
  }
  showZipVisualFrame(nextFrame)
  scheduleZipVisualFrameAdvance(runId, nextFrame)
}

function enqueueZipVisualFrames(items = []) {
  const completedItems = []
  items.forEach((item, index) => {
    const completedKey = `${item.name}:completed`
    if (item.source_url && item.result_url && item.status === 'completed' && !zipVisualSeen.has(completedKey)) {
      zipVisualSeen.add(completedKey)
      completedItems.push({ item, index })
    }
  })
  if (!completedItems.length) return
  const groupDurationMs = getZipGroupDuration(completedItems.length)
  const frames = completedItems.flatMap(({ item, index }) => [
    makeZipVisualFrame(item, index, 'source', groupDurationMs),
    makeZipVisualFrame(item, index, 'result', groupDurationMs)
  ])
  warmZipVisualFrames(frames)
  zipVisualQueue.value = [...zipVisualQueue.value, ...frames]
  playNextZipVisualFrame()
}

function clearZipSpeedSyncTimer() {
  if (zipSpeedSyncTimer) {
    window.clearTimeout(zipSpeedSyncTimer)
    zipSpeedSyncTimer = null
  }
}

function canSyncZipPlaybackSpeed() {
  return Boolean(zipStatus.value?.task_id && !['completed', 'failed'].includes(zipStatus.value.status))
}

function scheduleZipPlaybackSpeedSync() {
  clearZipSpeedSyncTimer()
  if (!canSyncZipPlaybackSpeed()) return
  const runId = ++zipSpeedSyncRunId
  zipSpeedSyncTimer = window.setTimeout(async () => {
    zipSpeedSyncTimer = null
    if (runId !== zipSpeedSyncRunId || !canSyncZipPlaybackSpeed()) return
    try {
      const { data } = await api.post(`/api/detect/zip/${zipStatus.value.task_id}/speed`, {
        playback_speed: clampZipPlaybackSpeed(zipPlaybackSpeed.value)
      })
      if (runId === zipSpeedSyncRunId) {
        applyZipStatus(data)
      }
    } catch (error) {
      ElMessage.error(error.response?.data?.detail || '更新检测演示速度失败')
    }
  }, 120)
}

function applyZipStatus(data) {
  const paused = Boolean(data.pause_requested || data.paused)
  syncZipDetectionPauseClock(paused)
  zipStatus.value = data
  warmZipStatusImages(data.preview_items || [], data.current_image)
  if (paused) {
    zipVisualPaused.value = true
    pauseZipVisualPlayback()
  }
  if (data.status === 'completed' || data.status === 'failed') {
    syncZipDetectionPauseClock(false)
  }
}

async function toggleZipPause() {
  if (!zipStatus.value?.task_id) return
  if (zipVisualPaused.value && !zipDetectionPauseActive.value) {
    zipVisualPaused.value = false
    playNextZipVisualFrame()
    return
  }

  zipPauseLoading.value = true
  try {
    if (zipDetectionPauseActive.value) {
      const { data } = await api.post(`/api/detect/zip/${zipStatus.value.task_id}/resume`)
      applyZipStatus(data)
      zipVisualPaused.value = false
      playNextZipVisualFrame()
      ElMessage.success('压缩包检测已继续')
    } else {
      zipVisualPaused.value = true
      pauseZipVisualPlayback()
      syncZipDetectionPauseClock(true)
      const { data } = await api.post(`/api/detect/zip/${zipStatus.value.task_id}/pause`)
      applyZipStatus(data)
      ElMessage.info('压缩包检测将在当前图片完成后暂停')
    }
  } catch (error) {
    syncZipDetectionPauseClock(false)
    if (!zipDetectionPauseActive.value) {
      zipVisualPaused.value = false
      playNextZipVisualFrame()
    }
    ElMessage.error(error.response?.data?.detail || '切换压缩包检测状态失败')
  } finally {
    zipPauseLoading.value = false
  }
}

async function fetchZipStatus() {
  if (!zipStatus.value?.task_id) return
  try {
    const { data } = await api.get(`/api/detect/zip/${zipStatus.value.task_id}`)
    applyZipStatus(data)
    enqueueZipVisualFrames(data.preview_items || [])
    if (data.status === 'completed' || data.status === 'failed') {
      stopZipPolling()
    }
  } catch (error) {
    stopZipPolling()
    zipStatus.value = {
      ...zipStatus.value,
      status: 'failed',
      message: error.response?.data?.detail || '获取压缩包检测进度失败'
    }
    syncZipDetectionPauseClock(false)
  }
}

function startZipPolling(taskId) {
  stopZipPolling()
  zipStatus.value = {
    task_id: taskId,
    status: 'queued',
    processed_images: 0,
    total_images: 0,
    skipped_files: [],
    preview_items: [],
    current_image: null,
    download_url: null,
    pause_requested: false,
    paused: false,
    message: '压缩包已上传，等待检测'
  }
  startZipDetectionClock()
  fetchZipStatus()
  zipPollTimer = window.setInterval(fetchZipStatus, 300)
}

async function submitZip() {
  if (!zipFile.value || !zipFile.value.name.toLowerCase().endsWith('.zip')) {
    ElMessage.warning('请选择 ZIP 压缩包')
    return
  }
  zipUploading.value = true
  zipUploadProgress.value = 0
  zipStatus.value = null
  resetZipVisualPlayback()
  stopZipPolling()
  try {
    const form = new FormData()
    form.append('file', zipFile.value)
    appendParams(form)
    form.append('playback_speed', String(clampZipPlaybackSpeed(zipPlaybackSpeed.value)))
    const { data } = await api.post('/api/detect/zip', form, {
      onUploadProgress(event) {
        if (event.total) {
          zipUploadProgress.value = Math.min(100, Math.round((event.loaded / event.total) * 100))
        }
      }
    })
    zipUploadProgress.value = 100
    startZipPolling(data.task_id)
    ElMessage.success('压缩包上传完成，开始检测')
  } catch (error) {
    ElMessage.error(error.response?.data?.detail || '压缩包上传失败')
  } finally {
    zipUploading.value = false
  }
}

function downloadZipResult() {
  if (!zipReadyToDownload.value) return
  const link = document.createElement('a')
  link.href = zipStatus.value.download_url
  link.download = `${zipStatus.value.task_id}_detected.zip`
  document.body.appendChild(link)
  link.click()
  link.remove()
}

async function submitImage() {
  if (!imageFile.value) {
    ElMessage.warning('请选择图片')
    return
  }
  imageLoading.value = true
  try {
    const form = new FormData()
    form.append('file', imageFile.value)
    appendParams(form)
    const { data } = await api.post('/api/detect/image', form)
    latestJob.value = data
    await Promise.all([fetchStats(), fetchJobs()])
    ElMessage.success('图片检测完成')
  } catch (error) {
    ElMessage.error(error.response?.data?.detail || '图片检测失败')
  } finally {
    imageLoading.value = false
  }
}

onMounted(() => {
  refreshAll()
  window.addEventListener('mousemove', moveZipViewerDrag)
  window.addEventListener('mouseup', stopZipViewerDrag)
  window.addEventListener('keydown', handleZipViewerKeydown)
})
watch(zipPlaybackSpeed, value => {
  zipPlaybackSpeed.value = clampZipPlaybackSpeed(value)
  rescheduleZipVisualFrameAdvance()
  scheduleZipPlaybackSpeedSync()
})
onBeforeUnmount(() => {
  stopZipPolling()
  stopZipVisualPlayback()
  clearZipSpeedSyncTimer()
  window.removeEventListener('mousemove', moveZipViewerDrag)
  window.removeEventListener('mouseup', stopZipViewerDrag)
  window.removeEventListener('keydown', handleZipViewerKeydown)
})
</script>
