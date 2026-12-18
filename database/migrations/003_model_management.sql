CREATE TABLE IF NOT EXISTS public.model_configurations (
  model_type VARCHAR(16) PRIMARY KEY,
  algorithm VARCHAR(32) NOT NULL,
  artifact_suffix VARCHAR(64) NOT NULL,
  parameters JSONB NOT NULL DEFAULT '{}'::jsonb,
  active BOOLEAN NOT NULL DEFAULT TRUE,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
