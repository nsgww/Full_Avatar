import type { Avatar, DemoAssets, Job, Meeting, TranscriptSummary } from './types'

async function readError(res: Response): Promise<string> {
  try {
    const data = await res.json()
    if (typeof data.detail === 'string') return data.detail
    return JSON.stringify(data.detail ?? data)
  } catch {
    return res.statusText || '请求失败'
  }
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init)
  if (!res.ok) {
    throw new Error(await readError(res))
  }
  return res.json() as Promise<T>
}

export interface RuntimeConfig {
  ab: Record<string, string | number | boolean>
  transcripts_base_url: string
  config: Record<string, string | number | boolean>
}

export function fetchAvatars(): Promise<{ avatars: Avatar[] }> {
  return request('/api/avatars')
}

export function fetchConfig(): Promise<RuntimeConfig> {
  return request('/api/config')
}

export function updateTranscriptsBase(url: string): Promise<{ transcripts_base_url: string }> {
  return request('/api/config/transcripts', {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ transcripts_base_url: url }),
  })
}

export function fetchTranscripts(q: string = '', limit: number = 50, offset: number = 0): Promise<{ total: number; meetings: Meeting[] }> {
  const params = new URLSearchParams({ limit: String(limit), offset: String(offset) })
  if (q) params.set('q', q)
  return request(`/api/transcripts?${params.toString()}`)
}

export function fetchTranscriptSummary(filename: string): Promise<TranscriptSummary> {
  return request(`/api/transcripts/${encodeURIComponent(filename)}/summary`)
}

export function fetchTranscriptText(filename: string): Promise<string> {
  return request(`/api/transcripts/${encodeURIComponent(filename)}/text`)
}

export function updateAb(patch: Record<string, string | number | boolean>): Promise<{ ab: Record<string, string | number | boolean> }> {
  return request('/api/config/ab', {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(patch),
  })
}

export function fetchJobs(): Promise<{ jobs: Job[] }> {
  return request('/api/jobs')
}

export function fetchJob(jobId: string): Promise<Job> {
  return request(`/api/jobs/${jobId}`)
}

export function fetchDemo(): Promise<DemoAssets> {
  return request('/api/demo')
}

export async function submitPrepare(form: FormData): Promise<Job> {
  return request('/api/jobs/prepare', { method: 'POST', body: form })
}

export async function submitSpeak(form: FormData): Promise<Job> {
  return request('/api/jobs/speak', { method: 'POST', body: form })
}

export async function blobFromUrl(url: string, filename: string, type: string): Promise<File> {
  const res = await fetch(url)
  if (!res.ok) throw new Error('示例素材读取失败')
  const blob = await res.blob()
  return new File([blob], filename, { type })
}
