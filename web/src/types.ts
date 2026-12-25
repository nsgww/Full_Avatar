export type JobStatus = 'queued' | 'running' | 'succeeded' | 'failed'
export type JobType = 'prepare' | 'speak'

export interface Avatar {
  avatar_id: string
  ready: boolean
  portrait_url: string
  loop_url: string
}

export interface Job {
  id: string
  type: JobType
  status: JobStatus
  stage: string
  progress: number
  message: string
  avatar_id: string
  text?: string
  error: string
  created_at: number
  updated_at: number
  video_url?: string
  download_url?: string
  loop_url?: string
}

export interface DemoAssets {
  avatar_id: string
  minutes: string
  portrait_url: string
  driving_url: string
}

export interface MeetingSpeaker {
  id: string
  utterances: number | null
}

export interface Meeting {
  id: string
  filename: string
  title: string
  source: string
  bytes?: number
  mtime?: number
  mtime_iso?: string
  line_count?: number
  speaker_count?: number
  speakers?: MeetingSpeaker[]
  has_summary?: boolean
  summary_provider?: string | null
  preview?: string
  summary_preview?: string
  transcript_url?: string
  summary_url?: string
}

export interface TranscriptSummary {
  filename: string
  summary: string
  text?: string
  provider?: string
}
