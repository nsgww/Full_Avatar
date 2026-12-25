import type { Avatar, DemoAssets, Job } from './types'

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
  config: Record<string, string | number | boolean>
}

export function fetchAvatars(): Promise<{ avatars: Avatar[] }> {
  return request('/api/avatars')
}

export function fetchConfig(): Promise<RuntimeConfig> {
  return request('/api/config')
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
