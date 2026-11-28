use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign};

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use thiserror::Error;

use crate::config::ModelRole;
use crate::error::OmpError;
use crate::tool::{CoreToolId, ToolDefinition};

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum WorkflowError {
    #[error("capability denied for role {role:?}: missing {missing:?} (required by {action})")]
    CapabilityDenied {
        role: ModelRole,
        missing: CapabilityMask,
        action: String,
    },

    #[error("invalid workflow specification: {0}")]
    InvalidSpec(String),

    #[error("workflow already finished with status {0:?}")]
    AlreadyFinished(WorkflowStatus),

    #[error("no deterministic transition from stage '{from}' on trigger '{trigger:?}'")]
    InvalidTransition {
        from: String,
        trigger: TransitionTrigger,
    },

    #[error("retry budget exceeded for stage '{stage}' (max visits: {max_visits})")]
    RetryBudgetExceeded { stage: String, max_visits: u32 },

    #[error("workflow step limit exceeded ({max_steps} steps)")]
    StepLimitExceeded { max_steps: usize },
}

impl From<WorkflowError> for OmpError {
    fn from(err: WorkflowError) -> Self {
        Self::Session(err.to_string())
    }
}

pub type WorkflowResult<T> = std::result::Result<T, WorkflowError>;

/// Fine-grained zero-trust capabilities enforced per subagent role and workflow stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Capability {
    Read,
    Search,
    Write,
    WorkspaceExec,
    Network,
    ToolsetMount,
    SubagentSpawn,
}

impl Capability {
    pub const ALL: [Self; 7] = [
        Self::Read,
        Self::Search,
        Self::Write,
        Self::WorkspaceExec,
        Self::Network,
        Self::ToolsetMount,
        Self::SubagentSpawn,
    ];

    const fn bit(self) -> u16 {
        match self {
            Self::Read => 1 << 0,
            Self::Search => 1 << 1,
            Self::Write => 1 << 2,
            Self::WorkspaceExec => 1 << 3,
            Self::Network => 1 << 4,
            Self::ToolsetMount => 1 << 5,
            Self::SubagentSpawn => 1 << 6,
        }
    }
}

/// Zero-trust capability bitmask governing tool, VFS, exec, and network permissions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct CapabilityMask(u16);

impl CapabilityMask {
    pub const EMPTY: Self = Self(0);
    pub const READ: Self = Self(Capability::Read.bit());
    pub const SEARCH: Self = Self(Capability::Search.bit());
    pub const WRITE: Self = Self(Capability::Write.bit());
    pub const WORKSPACE_EXEC: Self = Self(Capability::WorkspaceExec.bit());
    pub const NETWORK: Self = Self(Capability::Network.bit());
    pub const TOOLSET_MOUNT: Self = Self(Capability::ToolsetMount.bit());
    pub const SUBAGENT_SPAWN: Self = Self(Capability::SubagentSpawn.bit());

    /// Zero-trust capability profile for `ModelRole::Explorer` (Read + Search ONLY).
    pub const EXPLORER: Self = Self(Capability::Read.bit() | Capability::Search.bit());

    /// Zero-trust capability profile for `ModelRole::Coder` (Read + Search + Write + `WorkspaceExec`).
    pub const CODER: Self = Self(
        Capability::Read.bit()
            | Capability::Search.bit()
            | Capability::Write.bit()
            | Capability::WorkspaceExec.bit(),
    );

    /// Zero-trust capability profile for `ModelRole::Advisor` (Read + Search ONLY).
    pub const ADVISOR: Self = Self(Capability::Read.bit() | Capability::Search.bit());

    /// Full capability mask reserved for explicit top-level root orchestration.
    pub const ALL: Self = Self(
        Capability::Read.bit()
            | Capability::Search.bit()
            | Capability::Write.bit()
            | Capability::WorkspaceExec.bit()
            | Capability::Network.bit()
            | Capability::ToolsetMount.bit()
            | Capability::SubagentSpawn.bit(),
    );

    /// Returns the canonical zero-trust `CapabilityMask` assigned to `role`.
    pub const fn for_role(role: ModelRole) -> Self {
        match role {
            ModelRole::Explorer | ModelRole::Fast => Self::EXPLORER,
            ModelRole::Coder => Self::CODER,
            ModelRole::Advisor => Self::ADVISOR,
            ModelRole::Router | ModelRole::Compactor => Self::EMPTY,
        }
    }

    pub fn from_capabilities(caps: &[Capability]) -> Self {
        let mut bits = 0u16;
        for &cap in caps {
            bits |= cap.bit();
        }
        Self(bits)
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub const fn contains(self, cap: Capability) -> bool {
        (self.0 & cap.bit()) != 0
    }

    pub const fn contains_all(self, required: Self) -> bool {
        (self.0 & required.0) == required.0
    }

    pub const fn is_subset_of(self, allowed: Self) -> bool {
        (self.0 & allowed.0) == self.0
    }

    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[must_use]
    pub const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    #[must_use]
    pub const fn difference(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    #[must_use]
    pub const fn with(self, cap: Capability) -> Self {
        Self(self.0 | cap.bit())
    }

    #[must_use]
    pub const fn without(self, cap: Capability) -> Self {
        Self(self.0 & !cap.bit())
    }

    pub fn capabilities(self) -> Vec<Capability> {
        Capability::ALL
            .into_iter()
            .filter(|&c| self.contains(c))
            .collect()
    }

    /// Zero-trust attenuation: a child subagent never gets permissions outside `self` or `child_role`.
    #[must_use]
    pub const fn delegate_for_role(self, child_role: ModelRole) -> Self {
        self.intersection(Self::for_role(child_role))
    }

    /// Returns the minimum capabilities required to execute `tool`.
    pub const fn required_for_tool(tool: CoreToolId) -> Self {
        match tool {
            CoreToolId::Read => Self::READ,
            CoreToolId::HashEdit => Self::WRITE,
            CoreToolId::Search => Self::SEARCH,
            CoreToolId::Exec => Self::WORKSPACE_EXEC,
            CoreToolId::LoadToolset => Self::TOOLSET_MOUNT,
            CoreToolId::Subagent => Self::SUBAGENT_SPAWN,
        }
    }

    /// Returns the minimum capabilities required to invoke a lazy toolset operation.
    pub fn required_for_toolset(toolset: &str, op: Option<&str>) -> Self {
        match (toolset, op) {
            ("dap" | "kernel", _) => Self::TOOLSET_MOUNT.union(Self::WORKSPACE_EXEC),
            ("boat" | "browser" | "ssh" | "web_search" | "github", _) => {
                Self::TOOLSET_MOUNT.union(Self::NETWORK)
            }
            ("memory" | "skills", _) | ("docs", Some("read_pdf" | "query_sqlite")) => {
                Self::TOOLSET_MOUNT.union(Self::READ)
            }
            ("docs", _) => Self::TOOLSET_MOUNT.union(Self::READ).union(Self::NETWORK),
            _ => Self::TOOLSET_MOUNT
                .union(Self::WORKSPACE_EXEC)
                .union(Self::NETWORK),
        }
    }

    pub const fn allows_tool(self, tool: CoreToolId) -> bool {
        self.contains_all(Self::required_for_tool(tool))
    }

    pub fn authorize_required(
        self,
        role: ModelRole,
        required: Self,
        action: impl Into<String>,
    ) -> WorkflowResult<()> {
        let missing = required.difference(self);
        if missing.is_empty() {
            Ok(())
        } else {
            Err(WorkflowError::CapabilityDenied {
                role,
                missing,
                action: action.into(),
            })
        }
    }

    pub fn authorize_tool(self, role: ModelRole, tool: CoreToolId) -> WorkflowResult<()> {
        self.authorize_required(role, Self::required_for_tool(tool), tool.as_str())
    }

    pub fn authorize_toolset(
        self,
        role: ModelRole,
        toolset: &str,
        op: Option<&str>,
    ) -> WorkflowResult<()> {
        let action = op.map_or_else(
            || format!("load_toolset:{toolset}"),
            |operation| format!("load_toolset:{toolset}.{operation}"),
        );
        self.authorize_required(role, Self::required_for_toolset(toolset, op), action)
    }

    /// Filters tool definitions so subagents only see tools permitted by their capability mask.
    pub fn filter_tools(self, tools: &[ToolDefinition]) -> Vec<ToolDefinition> {
        tools
            .iter()
            .filter(|def| {
                CoreToolId::parse(&def.name).is_some_and(|tool_id| self.allows_tool(tool_id))
            })
            .cloned()
            .collect()
    }
}

impl BitOr for CapabilityMask {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        self.union(rhs)
    }
}

impl BitOrAssign for CapabilityMask {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for CapabilityMask {
    type Output = Self;

    fn bitand(self, rhs: Self) -> Self::Output {
        self.intersection(rhs)
    }
}

impl BitAndAssign for CapabilityMask {
    fn bitand_assign(&mut self, rhs: Self) {
        self.0 &= rhs.0;
    }
}

impl Serialize for CapabilityMask {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.capabilities().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for CapabilityMask {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let caps = Vec::<Capability>::deserialize(deserializer)?;
        Ok(Self::from_capabilities(&caps))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StageKind {
    Execute,
    Completed,
    Failed,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "trigger", content = "value", rename_all = "snake_case")]
pub enum TransitionTrigger {
    Success,
    Failure,
    NeedsReview,
    Approved,
    Rejected,
    Custom(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkflowStage {
    pub id: String,
    pub description: String,
    pub role: ModelRole,
    pub kind: StageKind,
    pub capabilities: CapabilityMask,
    pub use_speculative_vfs: bool,
    /// Maximum times this stage may be visited across retries (0 = unlimited up to `max_total_steps`).
    pub max_visits: u32,
}

impl WorkflowStage {
    /// Creates an active execution stage inheriting the zero-trust capability mask for `role`.
    pub fn execute(id: impl Into<String>, role: ModelRole, description: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            description: description.into(),
            role,
            kind: StageKind::Execute,
            capabilities: CapabilityMask::for_role(role),
            use_speculative_vfs: role == ModelRole::Coder,
            max_visits: 3,
        }
    }

    pub fn completed(id: impl Into<String>, description: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            description: description.into(),
            role: ModelRole::Router,
            kind: StageKind::Completed,
            capabilities: CapabilityMask::EMPTY,
            use_speculative_vfs: false,
            max_visits: 1,
        }
    }

    pub fn failed(id: impl Into<String>, description: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            description: description.into(),
            role: ModelRole::Router,
            kind: StageKind::Failed,
            capabilities: CapabilityMask::EMPTY,
            use_speculative_vfs: false,
            max_visits: 1,
        }
    }

    #[must_use]
    pub fn with_capabilities(mut self, mask: CapabilityMask) -> Self {
        self.capabilities = mask;
        self
    }

    #[must_use]
    pub const fn with_max_visits(mut self, max_visits: u32) -> Self {
        self.max_visits = max_visits;
        self
    }

    #[must_use]
    pub const fn with_speculative_vfs(mut self, use_vfs: bool) -> Self {
        self.use_speculative_vfs = use_vfs;
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkflowTransition {
    pub from: String,
    pub on: TransitionTrigger,
    pub to: String,
}

/// Deterministic finite state-machine pipeline specification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkflowSpec {
    pub name: String,
    pub initial_stage: String,
    pub max_total_steps: usize,
    pub stages: BTreeMap<String, WorkflowStage>,
    pub transitions: Vec<WorkflowTransition>,
}

impl WorkflowSpec {
    pub fn new(name: impl Into<String>, initial_stage: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            initial_stage: initial_stage.into(),
            max_total_steps: 24,
            stages: BTreeMap::new(),
            transitions: Vec::new(),
        }
    }

    #[must_use]
    pub const fn with_max_total_steps(mut self, max_total_steps: usize) -> Self {
        self.max_total_steps = max_total_steps;
        self
    }

    #[must_use]
    pub fn add_stage(mut self, stage: WorkflowStage) -> Self {
        self.stages.insert(stage.id.clone(), stage);
        self
    }

    #[must_use]
    pub fn add_transition(
        mut self,
        from: impl Into<String>,
        on: TransitionTrigger,
        to: impl Into<String>,
    ) -> Self {
        self.transitions.push(WorkflowTransition {
            from: from.into(),
            on,
            to: to.into(),
        });
        self
    }

    /// Standard 4-stage coding pipeline: `explore` -> `implement` -> `verify` -> `review` -> `done`.
    pub fn standard_coding_pipeline() -> Self {
        Self::new("standard_coding", "explore")
            .add_stage(WorkflowStage::execute(
                "explore",
                ModelRole::Explorer,
                "Read-only codebase mapping and symbol discovery",
            ))
            .add_stage(
                WorkflowStage::execute(
                    "implement",
                    ModelRole::Coder,
                    "Apply hash-anchored edits inside SpeculativeVfs",
                )
                .with_max_visits(4),
            )
            .add_stage(
                WorkflowStage::execute(
                    "verify",
                    ModelRole::Coder,
                    "Run targeted workspace checks against staged changes",
                )
                .with_capabilities(
                    CapabilityMask::READ | CapabilityMask::SEARCH | CapabilityMask::WORKSPACE_EXEC,
                )
                .with_max_visits(4),
            )
            .add_stage(
                WorkflowStage::execute(
                    "review",
                    ModelRole::Advisor,
                    "Independent read-only audit of diff and diagnostics",
                )
                .with_max_visits(3),
            )
            .add_stage(WorkflowStage::completed(
                "done",
                "Changes verified, reviewed, and committed",
            ))
            .add_stage(WorkflowStage::failed(
                "aborted",
                "Pipeline terminated without commit",
            ))
            .add_transition("explore", TransitionTrigger::Success, "implement")
            .add_transition("explore", TransitionTrigger::Failure, "aborted")
            .add_transition("implement", TransitionTrigger::Success, "verify")
            .add_transition("implement", TransitionTrigger::Failure, "aborted")
            .add_transition("verify", TransitionTrigger::Success, "review")
            .add_transition("verify", TransitionTrigger::NeedsReview, "review")
            .add_transition("verify", TransitionTrigger::Failure, "implement")
            .add_transition("review", TransitionTrigger::Approved, "done")
            .add_transition("review", TransitionTrigger::Success, "done")
            .add_transition("review", TransitionTrigger::Rejected, "implement")
            .add_transition("review", TransitionTrigger::Failure, "aborted")
    }

    /// Pure read-only discovery + architecture audit pipeline.
    pub fn read_only_audit_pipeline() -> Self {
        Self::new("read_only_audit", "explore")
            .add_stage(WorkflowStage::execute(
                "explore",
                ModelRole::Explorer,
                "Fast read-only scan of relevant modules",
            ))
            .add_stage(WorkflowStage::execute(
                "advise",
                ModelRole::Advisor,
                "Deep read-only architectural review",
            ))
            .add_stage(WorkflowStage::completed("done", "Audit report ready"))
            .add_stage(WorkflowStage::failed("aborted", "Audit aborted"))
            .add_transition("explore", TransitionTrigger::Success, "advise")
            .add_transition("explore", TransitionTrigger::Failure, "aborted")
            .add_transition("advise", TransitionTrigger::Success, "done")
            .add_transition("advise", TransitionTrigger::Approved, "done")
            .add_transition("advise", TransitionTrigger::Failure, "aborted")
    }

    /// Validates determinism, zero-trust capability bounds, and reachability of a `Completed` stage.
    pub fn validate(&self) -> WorkflowResult<()> {
        if self.name.trim().is_empty() {
            return Err(WorkflowError::InvalidSpec(
                "workflow name cannot be empty".to_string(),
            ));
        }
        if self.max_total_steps == 0 {
            return Err(WorkflowError::InvalidSpec(
                "max_total_steps must be at least 1".to_string(),
            ));
        }
        if !self.stages.contains_key(&self.initial_stage) {
            return Err(WorkflowError::InvalidSpec(format!(
                "initial stage '{}' not found",
                self.initial_stage
            )));
        }

        // Enforce zero-trust ceiling: no stage may grant permissions beyond its role profile.
        for stage in self.stages.values() {
            let role_ceiling = CapabilityMask::for_role(stage.role);
            if !stage.capabilities.is_subset_of(role_ceiling) {
                return Err(WorkflowError::InvalidSpec(format!(
                    "stage '{}' exceeds zero-trust ceiling for role {:?}",
                    stage.id, stage.role
                )));
            }
        }

        let mut seen_edges: BTreeSet<(&str, &TransitionTrigger)> = BTreeSet::new();
        let mut outgoing: BTreeMap<&str, Vec<&str>> = BTreeMap::new();

        for tr in &self.transitions {
            let Some(from_stage) = self.stages.get(&tr.from) else {
                return Err(WorkflowError::InvalidSpec(format!(
                    "transition references unknown source stage '{}'",
                    tr.from
                )));
            };
            if !self.stages.contains_key(&tr.to) {
                return Err(WorkflowError::InvalidSpec(format!(
                    "transition references unknown target stage '{}'",
                    tr.to
                )));
            }
            if from_stage.kind != StageKind::Execute {
                return Err(WorkflowError::InvalidSpec(format!(
                    "terminal stage '{}' cannot have outgoing transitions",
                    tr.from
                )));
            }
            if !seen_edges.insert((tr.from.as_str(), &tr.on)) {
                return Err(WorkflowError::InvalidSpec(format!(
                    "non-deterministic duplicate transition from '{}' on {:?}",
                    tr.from, tr.on
                )));
            }
            outgoing
                .entry(tr.from.as_str())
                .or_default()
                .push(tr.to.as_str());
        }

        for stage in self.stages.values() {
            if stage.kind == StageKind::Execute && !outgoing.contains_key(stage.id.as_str()) {
                return Err(WorkflowError::InvalidSpec(format!(
                    "non-terminal stage '{}' has no outgoing transitions",
                    stage.id
                )));
            }
        }

        // Verify at least one Completed terminal state is reachable from initial_stage.
        let mut visited = BTreeSet::new();
        let mut queue = VecDeque::new();
        visited.insert(self.initial_stage.as_str());
        queue.push_back(self.initial_stage.as_str());
        let mut reached_completed = false;

        while let Some(cur) = queue.pop_front() {
            if self.stages[cur].kind == StageKind::Completed {
                reached_completed = true;
            }
            if let Some(nexts) = outgoing.get(cur) {
                for &nxt in nexts {
                    if visited.insert(nxt) {
                        queue.push_back(nxt);
                    }
                }
            }
        }

        if !reached_completed {
            return Err(WorkflowError::InvalidSpec(
                "no Completed stage is reachable from initial_stage".to_string(),
            ));
        }

        Ok(())
    }

    pub fn next_stage_id(&self, from: &str, trigger: &TransitionTrigger) -> Option<&str> {
        self.transitions
            .iter()
            .find(|t| t.from == from && &t.on == trigger)
            .map(|t| t.to.as_str())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum WorkflowStatus {
    Running,
    Completed,
    Failed { reason: String },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransitionRecord {
    pub step: usize,
    pub from: String,
    pub trigger: TransitionTrigger,
    pub to: String,
    pub note: String,
}

/// Deterministic runtime executor for a validated [`WorkflowSpec`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkflowMachine {
    spec: WorkflowSpec,
    current_stage_id: String,
    step_count: usize,
    stage_visits: BTreeMap<String, u32>,
    history: Vec<TransitionRecord>,
    status: WorkflowStatus,
}

impl WorkflowMachine {
    pub fn start(spec: WorkflowSpec) -> WorkflowResult<Self> {
        spec.validate()?;
        let initial = spec.initial_stage.clone();
        let mut stage_visits = BTreeMap::new();
        stage_visits.insert(initial.clone(), 1);
        let status = match spec.stages[&initial].kind {
            StageKind::Execute => WorkflowStatus::Running,
            StageKind::Completed => WorkflowStatus::Completed,
            StageKind::Failed => WorkflowStatus::Failed {
                reason: spec.stages[&initial].description.clone(),
            },
        };
        Ok(Self {
            spec,
            current_stage_id: initial,
            step_count: 0,
            stage_visits,
            history: Vec::new(),
            status,
        })
    }

    pub fn spec(&self) -> &WorkflowSpec {
        &self.spec
    }

    pub fn current_stage(&self) -> &WorkflowStage {
        &self.spec.stages[&self.current_stage_id]
    }

    pub fn current_capabilities(&self) -> CapabilityMask {
        self.current_stage().capabilities
    }

    pub fn status(&self) -> &WorkflowStatus {
        &self.status
    }

    pub const fn is_finished(&self) -> bool {
        !matches!(self.status, WorkflowStatus::Running)
    }

    pub const fn step_count(&self) -> usize {
        self.step_count
    }

    pub fn history(&self) -> &[TransitionRecord] {
        &self.history
    }

    /// Enforces the active stage's zero-trust `CapabilityMask` before executing `tool`.
    pub fn authorize_tool(&self, tool: CoreToolId) -> WorkflowResult<()> {
        if self.is_finished() {
            return Err(WorkflowError::AlreadyFinished(self.status.clone()));
        }
        let stage = self.current_stage();
        stage.capabilities.authorize_tool(stage.role, tool)
    }

    /// Enforces the active stage's zero-trust `CapabilityMask` before invoking a lazy toolset.
    pub fn authorize_toolset(&self, toolset: &str, op: Option<&str>) -> WorkflowResult<()> {
        if self.is_finished() {
            return Err(WorkflowError::AlreadyFinished(self.status.clone()));
        }
        let stage = self.current_stage();
        stage
            .capabilities
            .authorize_toolset(stage.role, toolset, op)
    }

    /// Advances the state machine deterministically on `trigger`.
    pub fn advance(
        &mut self,
        trigger: TransitionTrigger,
        note: impl Into<String>,
    ) -> WorkflowResult<&WorkflowStage> {
        if self.is_finished() {
            return Err(WorkflowError::AlreadyFinished(self.status.clone()));
        }
        if self.step_count >= self.spec.max_total_steps {
            let reason = format!(
                "workflow step limit exceeded ({} steps)",
                self.spec.max_total_steps
            );
            self.status = WorkflowStatus::Failed { reason };
            return Err(WorkflowError::StepLimitExceeded {
                max_steps: self.spec.max_total_steps,
            });
        }

        let Some(next_id) = self
            .spec
            .next_stage_id(&self.current_stage_id, &trigger)
            .map(str::to_string)
        else {
            return Err(WorkflowError::InvalidTransition {
                from: self.current_stage_id.clone(),
                trigger,
            });
        };

        let next_stage = &self.spec.stages[&next_id];
        let visits = self.stage_visits.entry(next_id.clone()).or_insert(0);
        *visits += 1;
        if next_stage.max_visits > 0 && *visits > next_stage.max_visits {
            self.status = WorkflowStatus::Failed {
                reason: format!(
                    "retry budget exceeded for stage '{}' (max {})",
                    next_id, next_stage.max_visits
                ),
            };
            return Err(WorkflowError::RetryBudgetExceeded {
                stage: next_id,
                max_visits: next_stage.max_visits,
            });
        }

        self.step_count += 1;
        self.history.push(TransitionRecord {
            step: self.step_count,
            from: self.current_stage_id.clone(),
            trigger,
            to: next_id.clone(),
            note: note.into(),
        });
        self.current_stage_id = next_id;

        match self.spec.stages[&self.current_stage_id].kind {
            StageKind::Execute => {}
            StageKind::Completed => self.status = WorkflowStatus::Completed,
            StageKind::Failed => {
                self.status = WorkflowStatus::Failed {
                    reason: self.spec.stages[&self.current_stage_id].description.clone(),
                };
            }
        }

        Ok(self.current_stage())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tool::frozen_core_tool_definitions;

    #[test]
    fn capability_masks_enforce_zero_trust_per_role() {
        let explorer = CapabilityMask::for_role(ModelRole::Explorer);
        assert!(explorer.allows_tool(CoreToolId::Read));
        assert!(explorer.allows_tool(CoreToolId::Search));
        assert!(!explorer.allows_tool(CoreToolId::HashEdit));
        assert!(!explorer.allows_tool(CoreToolId::Exec));
        assert!(!explorer.contains(Capability::Network));
        assert!(matches!(
            explorer.authorize_tool(ModelRole::Explorer, CoreToolId::HashEdit),
            Err(WorkflowError::CapabilityDenied {
                role: ModelRole::Explorer,
                ..
            })
        ));
        assert!(matches!(
            explorer.authorize_toolset(ModelRole::Explorer, "boat", Some("exec")),
            Err(WorkflowError::CapabilityDenied { .. })
        ));

        let coder = CapabilityMask::for_role(ModelRole::Coder);
        assert!(coder.allows_tool(CoreToolId::Read));
        assert!(coder.allows_tool(CoreToolId::Search));
        assert!(coder.allows_tool(CoreToolId::HashEdit));
        assert!(coder.allows_tool(CoreToolId::Exec));
        assert!(!coder.contains(Capability::Network));

        let advisor = CapabilityMask::for_role(ModelRole::Advisor);
        assert!(advisor.allows_tool(CoreToolId::Read));
        assert!(advisor.allows_tool(CoreToolId::Search));
        assert!(!advisor.allows_tool(CoreToolId::HashEdit));
        assert!(!advisor.allows_tool(CoreToolId::Exec));

        // Attenuation prevents privilege escalation during child subagent delegation.
        let child_coder_from_explorer = explorer.delegate_for_role(ModelRole::Coder);
        assert_eq!(child_coder_from_explorer, CapabilityMask::EXPLORER);

        let all_defs = frozen_core_tool_definitions();
        let explorer_tools = explorer.filter_tools(&all_defs);
        assert_eq!(explorer_tools.len(), 2);
        assert!(
            explorer_tools
                .iter()
                .all(|t| t.name == "read" || t.name == "search")
        );
    }

    #[test]
    fn workflow_machine_executes_deterministic_retry_and_review_pipeline() {
        let spec = WorkflowSpec::standard_coding_pipeline();
        let mut machine = WorkflowMachine::start(spec).expect("valid spec");

        assert_eq!(machine.current_stage().id, "explore");
        machine.authorize_tool(CoreToolId::Read).expect("read ok");
        assert!(machine.authorize_tool(CoreToolId::HashEdit).is_err());

        machine
            .advance(TransitionTrigger::Success, "mapped target files")
            .expect("to implement");
        assert_eq!(machine.current_stage().id, "implement");
        assert!(machine.current_stage().use_speculative_vfs);
        machine
            .authorize_tool(CoreToolId::HashEdit)
            .expect("coder edits");
        machine
            .authorize_tool(CoreToolId::Exec)
            .expect("coder execs");

        machine
            .advance(TransitionTrigger::Success, "edits staged")
            .expect("to verify");
        assert_eq!(machine.current_stage().id, "verify");
        assert!(machine.authorize_tool(CoreToolId::HashEdit).is_err());
        machine
            .authorize_tool(CoreToolId::Exec)
            .expect("verify runs tests");

        // Test failed -> deterministic loop back to implement.
        machine
            .advance(TransitionTrigger::Failure, "unit test failed")
            .expect("back to implement");
        assert_eq!(machine.current_stage().id, "implement");

        machine
            .advance(TransitionTrigger::Success, "fixed edge case")
            .expect("to verify");
        machine
            .advance(TransitionTrigger::Success, "all tests green")
            .expect("to review");
        assert_eq!(machine.current_stage().id, "review");
        assert!(machine.authorize_tool(CoreToolId::Exec).is_err());

        machine
            .advance(TransitionTrigger::Approved, "clean diff")
            .expect("to done");
        assert_eq!(machine.status(), &WorkflowStatus::Completed);
        assert!(machine.is_finished());
        assert_eq!(machine.history().len(), 6);
    }

    #[test]
    fn workflow_spec_rejects_non_deterministic_or_privilege_escalating_specs() {
        let escalated = WorkflowSpec::new("bad_cap", "explore")
            .add_stage(
                WorkflowStage::execute("explore", ModelRole::Explorer, "should not write")
                    .with_capabilities(CapabilityMask::EXPLORER | CapabilityMask::WRITE),
            )
            .add_stage(WorkflowStage::completed("done", "done"))
            .add_transition("explore", TransitionTrigger::Success, "done");
        assert!(matches!(
            escalated.validate(),
            Err(WorkflowError::InvalidSpec(_))
        ));

        let duplicate_edge = WorkflowSpec::new("dup", "start")
            .add_stage(WorkflowStage::execute("start", ModelRole::Explorer, "s"))
            .add_stage(WorkflowStage::completed("a", "a"))
            .add_stage(WorkflowStage::completed("b", "b"))
            .add_transition("start", TransitionTrigger::Success, "a")
            .add_transition("start", TransitionTrigger::Success, "b");
        assert!(matches!(
            duplicate_edge.validate(),
            Err(WorkflowError::InvalidSpec(_))
        ));
    }

    #[test]
    fn workflow_enforces_retry_budget_and_read_only_audit_pipeline() {
        let audit = WorkflowSpec::read_only_audit_pipeline();
        let mut audit_machine = WorkflowMachine::start(audit).expect("audit");
        assert_eq!(
            audit_machine.current_capabilities(),
            CapabilityMask::EXPLORER
        );
        audit_machine
            .advance(TransitionTrigger::Success, "scanned")
            .expect("to advise");
        assert_eq!(audit_machine.current_stage().role, ModelRole::Advisor);
        audit_machine
            .advance(TransitionTrigger::Approved, "clean")
            .expect("to done");
        assert_eq!(audit_machine.status(), &WorkflowStatus::Completed);

        let bounded = WorkflowSpec::new("retry_cap", "work")
            .add_stage(WorkflowStage::execute("work", ModelRole::Coder, "w").with_max_visits(2))
            .add_stage(WorkflowStage::execute("check", ModelRole::Coder, "c").with_max_visits(2))
            .add_stage(WorkflowStage::completed("done", "done"))
            .add_transition("work", TransitionTrigger::Success, "check")
            .add_transition("check", TransitionTrigger::Failure, "work")
            .add_transition("check", TransitionTrigger::Success, "done");

        let mut machine = WorkflowMachine::start(bounded).expect("bounded");
        machine
            .advance(TransitionTrigger::Success, "try 1")
            .expect("check 1");
        machine
            .advance(TransitionTrigger::Failure, "fail 1")
            .expect("work 2");
        machine
            .advance(TransitionTrigger::Success, "try 2")
            .expect("check 2");
        let err = machine
            .advance(TransitionTrigger::Failure, "fail 2")
            .expect_err("retry budget exceeded");
        assert!(matches!(
            err,
            WorkflowError::RetryBudgetExceeded { max_visits: 2, .. }
        ));
        assert!(machine.is_finished());
    }
}
