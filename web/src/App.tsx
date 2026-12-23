import { useEffect, useMemo, useState, type FormEvent } from 'react'
import {
  blobFromUrl,
  fetchAvatars,
  fetchDemo,
  fetchJob,
  fetchJobs,
  submitPrepare,
  submitSpeak,
} from './api'
import type { Avatar, Job } from './types'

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
  }, [])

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

      {error ? <div className="banner error">{error}</div> : null}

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
                {portraitPreview || selectedAvatar?.portrait_url ? (
                  <img src={portraitPreview || selectedAvatar?.portrait_url} alt="人像预览" />
                ) : (
                  <span>照片预览</span>
                )}
              </div>
              <div className="preview">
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
                  <span>动作预览</span>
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
            <h2>任务进度</h2>
            <span>{activeJob ? `${TYPE_LABEL[activeJob.type]} · ${STATUS_LABEL[activeJob.status]}` : '等待提交'}</span>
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
              <button type="button" key={job.id} className="job-item" onClick={() => openJob(job)}>
                <span>
                  {TYPE_LABEL[job.type]} · {job.avatar_id}
                </span>
                <span>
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
