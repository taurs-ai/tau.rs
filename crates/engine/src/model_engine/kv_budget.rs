//! Pure KV memory-budget arithmetic. Device queries and model mutation belong
//! to the factory; callers supply the measured memory and per-token estimates.

use super::{EngineOptions, options::TokenLimits};
use crate::InferenceError;
use crate::model::ModelLoadError;

impl TokenLimits {
    /// Resolves omitted settings and rejects a context that the pool or checkpoint cannot hold.
    pub(super) fn resolve(
        self,
        model_context: usize,
    ) -> Result<(usize, usize), ModelLoadError> {
        let default = EngineOptions::DEFAULT_SERVING_TOKEN_LIMIT;
        let context = self.context_length.unwrap_or(default.min(model_context));
        let pool = self.max_total_tokens.unwrap_or(default);
        if context == 0 || pool == 0 {
            return Err(ModelLoadError::InvalidConfig(
                "serving token limits must be positive".to_owned(),
            ));
        }
        if context > model_context {
            return Err(ModelLoadError::InvalidConfig(format!(
                "--context-length {context} exceeds the checkpoint context of {model_context} tokens"
            )));
        }
        if context > pool {
            return Err(ModelLoadError::InvalidConfig(format!(
                "--context-length {context} exceeds --max-total-tokens {pool}; set the KV pool to at least {context} tokens"
            )));
        }
        Ok((context, pool))
    }
}

/// Retains the charged workspace reserve and cache capacity for a loaded model.
/// The factory computes the budget once and uses it to admit pooled requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct KvCacheBudget {
    pub(super) max_kv_cache_capacity: usize,
    pub(super) concurrent_requests: usize,
    pub(super) headroom_bytes: usize,
}

impl KvCacheBudget {
    /// Calculates startup capacity from a supplied memory snapshot and per-token
    /// storage/workspace costs. This function performs no device queries.
    pub(super) fn from_memory(
        free_bytes: usize,
        total_bytes: usize,
        kv_bytes_per_token: usize,
        workspace_bytes_per_token: usize,
        concurrent_requests: usize,
        measured_headroom: Option<usize>,
    ) -> Result<Self, ModelLoadError> {
        if free_bytes > total_bytes
            || kv_bytes_per_token == 0
            || concurrent_requests == 0
        {
            return Err(ModelLoadError::InvalidConfig(
                "invalid KV memory budget inputs".to_owned(),
            ));
        }
        // The caller measures free memory after loading weights. Charge the
        // context-scaled workspace separately from activations and graph scratch.
        // A free-memory snapshot cannot protect against later external GPU users.
        let headroom_bytes =
            measured_headroom.unwrap_or_else(|| workspace_headroom(total_bytes));
        let per_token = kv_bytes_per_token
            .checked_add(workspace_bytes_per_token)
            .ok_or_else(|| {
                ModelLoadError::InvalidConfig("KV memory estimate overflow".to_owned())
            })?;
        let max_kv_cache_capacity =
            free_bytes.saturating_sub(headroom_bytes) / per_token;
        if max_kv_cache_capacity / concurrent_requests == 0 {
            return Err(ModelLoadError::InvalidConfig(format!(
                "insufficient free VRAM for KV cache after reserving {headroom_bytes} \
                 bytes of workspace headroom"
            )));
        }
        Ok(Self {
            max_kv_cache_capacity,
            concurrent_requests,
            headroom_bytes,
        })
    }

    /// Divides the global token capacity and clips it to the model context limit.
    pub(super) fn per_request_capacity(self, context_window: usize) -> usize {
        (self.max_kv_cache_capacity / self.concurrent_requests).min(context_window)
    }

    /// Charges persistent K/V for the pool and retained attention scratch for one context.
    /// The server rejects insufficient space before advertising the requested limits.
    pub(super) fn validate_server_memory(
        free: usize,
        total: usize,
        kv: usize,
        workspace: usize,
        decode_workspace_bytes: usize,
        context: usize,
        pool: usize,
        measured_headroom: Option<usize>,
    ) -> Result<usize, ModelLoadError> {
        let headroom = measured_headroom.unwrap_or_else(|| workspace_headroom(total));
        let required = kv
            .checked_mul(pool)
            .and_then(|bytes| bytes.checked_add(workspace.checked_mul(context)?))
            .and_then(|bytes| bytes.checked_add(decode_workspace_bytes))
            .and_then(|bytes| bytes.checked_add(headroom))
            .ok_or_else(|| {
                ModelLoadError::InvalidConfig("KV memory estimate overflow".to_owned())
            })?;
        if required > free {
            return Err(ModelLoadError::InvalidConfig(format!(
                "--max-total-tokens {pool} and --context-length {context} require {required} free VRAM bytes after loading weights, available {free}; reduce the requested limits"
            )));
        }
        Ok(headroom)
    }
}

fn workspace_headroom(total: usize) -> usize {
    (2 * 1024 * 1024 * 1024).max(total / 4)
}

/// Returns measured workspace headroom for a device running the CUTLASS
/// BF16 MoE prefill profile. Model weights have already been charged.
pub(super) fn measured_cutlass_headroom(device_name: &str) -> Option<usize> {
    const GIB: usize = 1024 * 1024 * 1024;
    if device_name.starts_with("NVIDIA H200") {
        Some(16 * GIB)
    } else if device_name == "NVIDIA GeForce RTX 5060 Ti" {
        Some(2 * GIB)
    } else {
        None
    }
}

/// Pure request-limit failures. The engine owns failure logging and API reporting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RequestLimitError {
    KvCapacityExceeded {
        prompt_tokens: usize,
        capacity: usize,
    },
    KvReservationExceeded {
        requested_tokens: usize,
        capacity: usize,
    },
    TokenBudgetOverflow,
    ContextOverflow {
        requested_tokens: usize,
        context_window: usize,
    },
}

impl From<RequestLimitError> for InferenceError {
    fn from(error: RequestLimitError) -> Self {
        let message = match error {
            RequestLimitError::KvCapacityExceeded {
                prompt_tokens,
                capacity,
            } => format!(
                "prompt has {prompt_tokens} tokens but the KV cache limit is \
                 {capacity}; shorten the prompt to leave room for output"
            ),
            RequestLimitError::KvReservationExceeded {
                requested_tokens,
                capacity,
            } => format!(
                "request needs {requested_tokens} KV tokens but the KV cache limit is {capacity}"
            ),
            RequestLimitError::TokenBudgetOverflow => {
                "request token budget overflow".to_owned()
            }
            RequestLimitError::ContextOverflow {
                requested_tokens,
                context_window,
            } => format!(
                "request needs {requested_tokens} tokens but model context is \
                 {context_window}"
            ),
        };
        Self::Backend(message)
    }
}

/// Validates the full serving request without shortening its output budget.
/// The last sampled token is returned without being fed back into the model.
pub(super) fn validate_serving_request(
    prompt_tokens: usize,
    requested_limit: usize,
    context_window: usize,
    budget: Option<KvCacheBudget>,
) -> Result<usize, RequestLimitError> {
    if prompt_tokens > context_window {
        return Err(RequestLimitError::ContextOverflow {
            requested_tokens: prompt_tokens,
            context_window,
        });
    }
    let needed = prompt_tokens
        .checked_add(requested_limit.saturating_sub(1))
        .ok_or(RequestLimitError::TokenBudgetOverflow)?;
    if let Some(budget) = budget {
        let capacity = budget.max_kv_cache_capacity / budget.concurrent_requests;
        if needed > capacity {
            return Err(RequestLimitError::KvReservationExceeded {
                requested_tokens: needed,
                capacity,
            });
        }
    }
    if needed > context_window {
        return Err(RequestLimitError::ContextOverflow {
            requested_tokens: needed,
            context_window,
        });
    }
    Ok(requested_limit)
}

/// Limits outputs while retaining the full prompt and checking the model context.
/// The caller handles zero-output requests and empty prompts before this policy.
/// Capping must precede addition: even a usize::MAX requested limit can fit when
/// an automatic KV budget reduces it. No device, model or instrumentation is used.
pub(super) fn effective_output_limit(
    prompt_tokens: usize,
    requested_limit: usize,
    context_window: usize,
    budget: Option<KvCacheBudget>,
) -> Result<usize, RequestLimitError> {
    let effective = if let Some(budget) = budget {
        let capacity = budget.per_request_capacity(context_window);
        let remaining = capacity
            .checked_sub(prompt_tokens)
            .filter(|&n| n > 0)
            .ok_or(RequestLimitError::KvCapacityExceeded {
                prompt_tokens,
                capacity,
            })?;
        requested_limit.min(remaining)
    } else {
        requested_limit
    };
    let requested_tokens = prompt_tokens
        .checked_add(effective)
        .ok_or(RequestLimitError::TokenBudgetOverflow)?;
    if requested_tokens > context_window {
        return Err(RequestLimitError::ContextOverflow {
            requested_tokens,
            context_window,
        });
    }
    Ok(effective)
}
