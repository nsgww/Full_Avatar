import { useEffect, useMemo, useState, type FormEvent } from 'react'
import {
  blobFromUrl,
  fetchAvatars,
  fetchConfig,
  fetchDemo,
  fetchTranscriptSummary,
  fetchTranscripts,
  fetchJob,
  fetchJobs,
  submitPrepare,
  submitSpeak,
  updateTranscriptsBase,
  updateAb,
} from './api'
import type { Avatar, Job, Meeting } from './types'

type AbValue = string | number | boolean
type AbKey = 'use_float16' | 'parsing_mode' | 'encode_preset' | 'encode_codec' | 'loop_temporal_smooth' | 'silence_close_rms' | 'silence_open_rms'

const AB_OPTIONS: { key: AbKey; label: string; hint: string; values: { value: AbValue; label: string }[] }[] = [
  {
    key: 'use_float16',
    label: '半精度推理',
    hint: '关闭后口型细节更柔和，速度略慢',
    values: [{ value: true, label: 'FP16' }, { value: false, label: 'FP32' }],
  },
  {
    key: 'parsing_mode',
    label: '面部解析',
    hint: '对比下颌贴合效果',
    values: [{ value: 'jaw', label: 'jaw' }, { value: 'raw', label: 'raw' }, { value: 'neck', label: 'neck' }],
  },
  {
    key: 'encode_preset',
    label: '编码速度',
    hint: '开发板上可调 fast/veryfast 提速',
    values: [{ value: 'fast', label: 'fast' }, { value: 'veryfast', label: 'veryfast' }, { value: 'ultrafast', label: 'ultrafast' }],
  },
  {
    key: 'encode_codec',
    label: '编码器',
    hint: 'Jetson 板可选 h264_nvmpi 硬件编码',
    values: [{ value: 'libx264', label: 'x264 软编' }, { value: 'h264_nvmpi', label: 'nvmpi 硬编' }, { value: 'h264_nvenc', label: 'nvenc 硬编' }],
  },
  {
    key: 'loop_temporal_smooth',
    label: '动作平滑',
    hint: '数值越大越稳，过高会变绵软',
    values: [{ value: 0, label: '关闭' }, { value: 0.2, label: '轻' }, { value: 0.35, label: '标准' }, { value: 0.5, label: '强' }],
  },
  {
    key: 'silence_close_rms',
    label: '静音闭嘴阈值',
    hint: '偏低保留轻声，偏高静音更干净',
    values: [{ value: 0.006, label: '灵敏' }, { value: 0.008, label: '标准' }, { value: 0.012, label: '严格' }],
  },
  {
    key: 'silence_open_rms',
    label: '开口阈值',
    hint: '与闭嘴阈值配对使用',
    values: [{ value: 0.014, label: '灵敏' }, { value: 0.018, label: '标准' }, { value: 0.025, label: '严格' }],
  },
]

const STATUS_LABEL: Record<Job['status'], string> = {
  queued: '排队中',
  running: '进行中',
  succeeded: '已完成',
  failed: '失败',
}

const TYPE_LABEL: Record<Job['type'], string> = {
  prepare: '准备形象',
  speak: '播报纪要',
}

const SOURCE_LABEL: Record<string, string> = {
  multicast: '组播',
  stream: '本机麦克风',
  local_mic: '板载麦克风',
  offline: '文件转写',
}

function isActive(job: Job | null): boolean {
  return Boolean(job && (job.status === 'queued' || job.status === 'running'))
}

export default function App() {
  const [avatars, setAvatars] = useState<Avatar[]>([])
  const [jobs, setJobs] = useState<Job[]>([])
  const [avatarId, setAvatarId] = useState('demo')
  const [minutes, setMinutes] = useState('')
  const [portraitFile, setPortraitFile] = useState<File | null>(null)
  const [drivingFile, setDrivingFile] = useState<File | null>(null)
  const [audioFile, setAudioFile] = useState<File | null>(null)
  const [portraitPreview, setPortraitPreview] = useState('')
  const [drivingPreview, setDrivingPreview] = useState('')
  const [activeJob, setActiveJob] = useState<Job | null>(null)
  const [playerUrl, setPlayerUrl] = useState('')
  const [downloadUrl, setDownloadUrl] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [ab, setAb] = useState<Record<string, AbValue>>({})
  const [abBusy, setAbBusy] = useState(false)
  const [transcriptsBase, setTranscriptsBase] = useState('')
  const [transcriptsBaseDraft, setTranscriptsBaseDraft] = useState('')
  const [meetings, setMeetings] = useState<Meeting[]>([])
  const [meetingTotal, setMeetingTotal] = useState(0)
  const [meetingQuery, setMeetingQuery] = useState('')
  const [meetingError, setMeetingError] = useState('')
  const [meetingLoading, setMeetingLoading] = useState(false)
  const [selectedMeeting, setSelectedMeeting] = useState<Meeting | null>(null)

  const selectedAvatar = useMemo(
    () => avatars.find((item) => item.avatar_id === avatarId) ?? null,
    [avatars, avatarId],
  )

  async function refresh() {
    const [avatarData, jobData] = await Promise.all([fetchAvatars(), fetchJobs()])
    setAvatars(avatarData.avatars)
    setJobs(jobData.jobs)
    if (!avatarData.avatars.some((item) => item.avatar_id === avatarId) && avatarData.avatars[0]) {
      setAvatarId(avatarData.avatars[0].avatar_id)
    }
  }

  useEffect(() => {
    refresh().catch((err: Error) => setError(err.message))
    fetchDemo()
      .then((demo) => {
        setMinutes((current) => current || demo.minutes)
      })
      .catch((err: Error) => setError(err.message))
    fetchConfig()
      .then((cfg) => {
        setAb(cfg.ab)
        setTranscriptsBase(cfg.transcripts_base_url || '')
        setTranscriptsBaseDraft(cfg.transcripts_base_url || '')
      })
      .catch(() => setAb({}))
  }, [])

  async function saveTranscriptsBase(): Promise<boolean> {
    setMeetingError('')
    const url = transcriptsBaseDraft.trim()
    try {
      const res = await updateTranscriptsBase(url)
      setTranscriptsBase(res.transcripts_base_url)
      setTranscriptsBaseDraft(res.transcripts_base_url)
      return true
    } catch (err) {
      setMeetingError(err instanceof Error ? err.message : '接口地址保存失败')
      return false
    }
  }

  async function loadMeetings(query: string = meetingQuery) {
    setMeetingLoading(true)
    setMeetingError('')
    try {
      const res = await fetchTranscripts(query.trim(), 100)
      setMeetings(res.meetings)
      setMeetingTotal(res.total)
    } catch (err) {
      setMeetingError(err instanceof Error ? err.message : '获取会议列表失败')
      setMeetings([])
    } finally {
      setMeetingLoading(false)
    }
  }

  async function pickMeeting(meeting: Meeting) {
    setSelectedMeeting(meeting)
    setMeetingError('')
    if (meeting.has_summary) {
      try {
        const res = await fetchTranscriptSummary(meeting.filename)
        setMinutes(res.summary || res.text || '')
      } catch (err) {
        setMeetingError(err instanceof Error ? err.message : '获取纪要失败')
      }
    }
  }

  async function changeAb(key: AbKey, value: AbValue) {
    setAbBusy(true)
    setError('')
    try {
      const res = await updateAb({ [key]: value })
      setAb(res.ab)
    } catch (err) {
      setError(err instanceof Error ? err.message : '参数更新失败')
    } finally {
      setAbBusy(false)
    }
  }

  useEffect(() => {
    if (!portraitFile) {
      setPortraitPreview('')
      return
    }
    const url = URL.createObjectURL(portraitFile)
    setPortraitPreview(url)
    return () => URL.revokeObjectURL(url)
  }, [portraitFile])

  useEffect(() => {
    if (!drivingFile) {
      setDrivingPreview('')
      return
    }
    const url = URL.createObjectURL(drivingFile)
    setDrivingPreview(url)
    return () => URL.revokeObjectURL(url)
  }, [drivingFile])

  useEffect(() => {
    if (!isActive(activeJob)) return
    const timer = window.setInterval(() => {
      fetchJob(activeJob!.id)
        .then((job) => {
          setActiveJob(job)
          if (job.status === 'succeeded') {
            if (job.type === 'speak' && job.video_url) {
              setPlayerUrl(`${job.video_url}?t=${Date.now()}`)
              setDownloadUrl(job.download_url || job.video_url)
            }
            refresh().catch((err: Error) => setError(err.message))
          }
          if (job.status === 'failed') {
            setError(job.error || job.message)
            refresh().catch((err: Error) => setError(err.message))
          }
        })
        .catch((err: Error) => setError(err.message))
    }, 1000)
    return () => window.clearInterval(timer)
  }, [activeJob])

  async function fillDemoAssets() {
    setError('')
    try {
      const demo = await fetchDemo()
      const [portrait, driving] = await Promise.all([
        blobFromUrl(demo.portrait_url, 'portrait.jpg', 'image/jpeg'),
        blobFromUrl(demo.driving_url, 'driving.mp4', 'video/mp4'),
      ])
      setAvatarId(demo.avatar_id)
      setPortraitFile(portrait)
      setDrivingFile(driving)
      setMinutes(demo.minutes)
    } catch (err) {
      setError(err instanceof Error ? err.message : '示例素材加载失败')
    }
  }

  async function onPrepare(event: FormEvent) {
    event.preventDefault()
    setError('')
    if (!portraitFile || !drivingFile) {
      setError('请先选择人像照片和驱动视频')
      return
    }
    const form = new FormData()
    form.set('avatar_id', avatarId.trim() || 'demo')
    form.set('portrait', portraitFile)
    form.set('driving', drivingFile)
    setBusy(true)
    try {
      const job = await submitPrepare(form)
      setActiveJob(job)
      await refresh()
    } catch (err) {
      setError(err instanceof Error ? err.message : '提交失败')
    } finally {
      setBusy(false)
    }
  }

  async function onSpeak(event: FormEvent) {
    event.preventDefault()
    setError('')
    if (!selectedAvatar?.ready) {
      setError('请先准备可用形象')
      return
    }
    if (!minutes.trim() && !audioFile) {
      setError('请填写会议纪要，或上传已有录音')
      return
    }
    const form = new FormData()
    form.set('avatar_id', selectedAvatar.avatar_id)
    form.set('text', minutes)
    if (audioFile) form.set('audio', audioFile)
    setBusy(true)
    try {
      const job = await submitSpeak(form)
      setActiveJob(job)
      setPlayerUrl('')
      setDownloadUrl('')
      await refresh()
    } catch (err) {
      setError(err instanceof Error ? err.message : '提交失败')
    } finally {
      setBusy(false)
    }
  }

  function openJob(job: Job) {
    setActiveJob(job)
    setError(job.status === 'failed' ? job.error || job.message : '')
    if (job.type === 'speak' && job.status === 'succeeded' && job.video_url) {
      setPlayerUrl(job.video_url)
      setDownloadUrl(job.download_url || job.video_url)
    }
  }

  return (
    <div className="page">
      <header className="hero">
        <div>
          <p className="eyebrow">MeetingAvatar</p>
          <h1>会议纪要数字人播报台</h1>
          <p className="lead">先准备形象，再提交纪要。系统会离线生成可播放、可下载的成片。</p>
        </div>
        <button type="button" className="ghost" onClick={() => fillDemoAssets()}>
          填入示例素材
        </button>
      </header>

      {error ? <div className="banner error" role="alert">{error}</div> : null}

      <main className="grid">
        <section className="card">
          <div className="card-head">
            <h2>1. 准备形象</h2>
            <span>每个数字人做一次</span>
          </div>
          <form onSubmit={onPrepare} className="stack">
            <label>
              形象编号
              <input value={avatarId} onChange={(e) => setAvatarId(e.target.value)} placeholder="demo" />
            </label>
            <label>
              人像照片
              <input
                type="file"
                accept="image/jpeg,image/png,image/webp"
                onChange={(e) => setPortraitFile(e.target.files?.[0] ?? null)}
              />
              <span className="file-name">{portraitFile ? portraitFile.name : '未选择照片'}</span>
            </label>
            <label>
              驱动视频
              <input
                type="file"
                accept="video/mp4,video/quicktime,video/webm"
                onChange={(e) => setDrivingFile(e.target.files?.[0] ?? null)}
              />
              <span className="file-name">{drivingFile ? drivingFile.name : '未选择视频'}</span>
            </label>
            <div className="preview-row">
              <div className="preview">
                <div className="preview-label">人像照片</div>
                {portraitPreview || selectedAvatar?.portrait_url ? (
                  <img src={portraitPreview || selectedAvatar?.portrait_url} alt="人像预览" />
                ) : (
                  <span className="preview-empty">照片预览</span>
                )}
              </div>
              <div className="preview">
                <div className="preview-label">头部动作</div>
                {drivingPreview || selectedAvatar?.loop_url ? (
                  <video
                    src={drivingPreview || selectedAvatar?.loop_url}
                    muted
                    loop
                    autoPlay
                    playsInline
                    controls
                  />
                ) : (
                  <span className="preview-empty">动作预览</span>
                )}
              </div>
            </div>
            <button type="submit" disabled={busy || isActive(activeJob)}>
              开始准备形象
            </button>
          </form>
        </section>

        <section className="card">
          <div className="card-head">
            <h2>2. 播报纪要</h2>
            <span>可反复提交不同文本</span>
          </div>
          <form onSubmit={onSpeak} className="stack">
            <label>
              使用形象
              <select value={avatarId} onChange={(e) => setAvatarId(e.target.value)}>
                {avatars.length === 0 ? <option value={avatarId}>{avatarId}</option> : null}
                {avatars.map((item) => (
                  <option key={item.avatar_id} value={item.avatar_id}>
                    {item.avatar_id}
                    {item.ready ? ' · 可用' : ' · 未完成'}
                  </option>
                ))}
              </select>
            </label>
            <label>
              会议纪要
              <textarea
                value={minutes}
                onChange={(e) => setMinutes(e.target.value)}
                rows={12}
                placeholder="支持普通文本或简单 Markdown"
              />
            </label>
            <label>
              已有录音（可选）
              <input
                type="file"
                accept="audio/wav,audio/mpeg,audio/mp4"
                onChange={(e) => setAudioFile(e.target.files?.[0] ?? null)}
              />
              <span className="file-name">{audioFile ? audioFile.name : '未选择录音'}</span>
            </label>
            <button type="submit" disabled={busy || isActive(activeJob) || !selectedAvatar?.ready}>
              生成播报成片
            </button>
          </form>
        </section>

        <section className="card wide">
          <div className="card-head">
            <h2>选择会议纪要</h2>
            <span>从转写服务拉取会议列表，选中后自动填入播报文本</span>
          </div>
          <div className="url-row">
            <label className="url-field">
              转写服务地址
              <input
                value={transcriptsBaseDraft}
                onChange={(e) => setTranscriptsBaseDraft(e.target.value)}
                placeholder="http://192.168.1.10:9000"
              />
            </label>
            <button
              type="button"
              className="ghost-btn"
              onClick={async () => {
                const ok = await saveTranscriptsBase()
                if (ok) loadMeetings('')
              }}
            >
              保存并加载
            </button>
          </div>
          {transcriptsBase ? (
            <>
              <div className="meeting-toolbar">
                <span className="muted meeting-count">共 {meetingTotal} 条</span>
                <input
                  className="meeting-search"
                  value={meetingQuery}
                  onChange={(e) => setMeetingQuery(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') loadMeetings()
                  }}
                  placeholder="按文件名或内容预览搜索"
                />
                <button type="button" className="ghost-btn" onClick={() => loadMeetings()} disabled={meetingLoading}>
                  {meetingLoading ? '加载中…' : '刷新'}
                </button>
              </div>
              {meetingError ? <div className="banner error" role="alert">{meetingError}</div> : null}
              <div className="meeting-list">
                {meetings.length === 0 ? (
                  <p className="muted">{meetingLoading ? '正在加载会议列表…' : '没有匹配的会议记录。'}</p>
                ) : (
                  meetings.map((meeting) => (
                    <button
                      type="button"
                      key={meeting.id || meeting.filename}
                      className={`meeting-item ${selectedMeeting?.filename === meeting.filename ? 'selected' : ''}`}
                      onClick={() => pickMeeting(meeting)}
                    >
                      <span className="meeting-main">
                        <span className="meeting-title">{meeting.title || meeting.filename}</span>
                        <span className={`tag ${meeting.has_summary ? 'tag-ok' : 'tag-muted'}`}>
                          {meeting.has_summary ? '有纪要' : '无纪要'}
                        </span>
                        <span className="tag tag-muted">{SOURCE_LABEL[meeting.source] || '其他'}</span>
                      </span>
                      <span className="meeting-meta">
                        {meeting.mtime_iso || ''}
                        {meeting.summary_preview ? ` · ${meeting.summary_preview.slice(0, 40)}` : ''}
                      </span>
                    </button>
                  ))
                )}
              </div>
              {selectedMeeting ? (
                <p className="muted meeting-note">
                  已载入「{selectedMeeting.title || selectedMeeting.filename}」的纪要，可直接生成播报或先在上方编辑文本。
                </p>
              ) : null}
            </>
          ) : (
            <p className="muted">请先填写转写服务接口地址并保存，之后即可浏览和选择会议。</p>
          )}
        </section>

        <section className="card wide">
          <div className="card-head">
            <h2>效果对比</h2>
            <span>调整后重新提交播报即可生效；动作平滑需重建形象</span>
          </div>
          <div className="ab-grid">
            {AB_OPTIONS.map((item) => (
              <div className="ab-item" key={item.key}>
                <div className="ab-copy">
                  <strong>{item.label}</strong>
                  <span>{item.hint}</span>
                </div>
                <div className="segmented" role="group" aria-label={item.label}>
                  {item.values.map((opt) => (
                    <button
                      key={String(opt.value)}
                      type="button"
                      className={ab[item.key] === opt.value ? 'active' : ''}
                      disabled={abBusy || Object.keys(ab).length === 0}
                      onClick={() => changeAb(item.key, opt.value)}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </section>

        <section className="card wide">
          <div className="card-head">
            <h2>任务进度</h2>
                <span className={`status-pill pill-${activeJob?.status || 'idle'}`}>
              {activeJob ? `${TYPE_LABEL[activeJob.type]} · ${STATUS_LABEL[activeJob.status]}` : '等待提交'}
            </span>
          </div>
          {activeJob ? (
            <div className="progress-block">
              <div className="progress-meta">
                <strong>{activeJob.message}</strong>
                <span>{activeJob.progress}%</span>
              </div>
              <div className="bar">
                <i style={{ width: `${activeJob.progress}%` }} />
              </div>
              {activeJob.error ? <p className="muted">{activeJob.error}</p> : null}
            </div>
          ) : (
            <p className="muted">提交准备或播报后，这里会显示当前阶段。</p>
          )}

          <div className="player-block">
            {playerUrl ? (
              <>
                <div className="player-stage">
                  <video key={playerUrl} src={playerUrl} controls playsInline />
                </div>
                <a className="download" href={downloadUrl || playerUrl} download>
                  下载成片
                </a>
              </>
            ) : (
              <p className="muted">成片生成后可在此播放和下载。</p>
            )}
          </div>
        </section>

        <section className="card wide">
          <div className="card-head">
            <h2>最近任务</h2>
            <span>形象准备和播报分开记录</span>
          </div>
          <div className="job-list">
            {jobs.length === 0 ? <p className="muted">还没有任务。</p> : null}
            {jobs.map((job) => (
              <button
                type="button"
                key={job.id}
                className={`job-item ${activeJob?.id === job.id ? 'selected' : ''}`}
                onClick={() => openJob(job)}
              >
                <span className="job-main">
                  <span className="job-type">{TYPE_LABEL[job.type]}</span>
                  <span className="job-avatar">{job.avatar_id}</span>
                </span>
                <span className="job-meta">
                  <span className={`status-dot status-${job.status}`} />
                  {STATUS_LABEL[job.status]} · {job.progress}%
                </span>
              </button>
            ))}
          </div>
        </section>
      </main>
    </div>
  )
}
