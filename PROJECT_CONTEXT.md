# NEXORA --- Master Project Context & AI Execution Guide

**Document type:** Project constitution, technical context, and AI-agent
handoff\
**Project name:** NEXORA *(working name; verify name availability before
public release)*\
**Status:** Concept and planning baseline --- implementation has not yet
been verified\
**Version:** 0.1\
**Last updated:** 2026-12-11

------------------------------------------------------------------------

## 0. Instructions to the AI or engineering team receiving this document

You are being given responsibility for helping design, implement, test,
document, and deliver **NEXORA**, an original embodied-AI and robotics
project.

Treat this document as the project's starting source of truth. Do not
assume that code, datasets, trained models, hardware integrations,
benchmarks, or results already exist. Establish what is present in the
repository before making claims about it.

### Your operating rules

1.  **Start with repository discovery.** Inspect the complete
    repository, existing documentation, configuration, dependencies,
    tests, and Git state before changing anything.
2.  **Do not fabricate progress.** Distinguish clearly between
    implemented, partially implemented, planned, experimentally
    validated, and unverified features.
3.  **Build incrementally.** Deliver a working vertical slice before
    expanding the system into many disconnected modules.
4.  **Make decisions explicit.** If a decision is reversible and
    low-risk, propose a sensible default and record it. If it changes
    the project's research question, safety profile, hardware
    requirements, or architecture substantially, ask the owner.
5.  **Preserve traceability.** Link requirements to design decisions,
    code modules, tests, experiments, and documented results.
6.  **Prefer reproducible engineering.** Pin dependencies where
    practical, provide setup scripts, configuration examples,
    deterministic seeds where supported, and repeatable evaluation
    commands.
7.  **Do not claim research novelty without evidence.** Perform a
    literature and prior-art review before describing any method as
    novel or state of the art.
8.  **Do not claim sim-to-real success without physical-robot
    evidence.** Simulation results and hardware results must be reported
    separately.
9.  **Protect people and equipment.** Treat real-robot operation as a
    gated capability requiring limits, emergency-stop procedures,
    supervised testing, and a documented safety review.
10. **Keep this document current.** When the owner approves a meaningful
    change to scope, architecture, requirements, or milestones, update
    this document and the relevant architecture decision record.

### First response expected from an AI agent

Before implementing, report: - repository structure and current state; -
available hardware, operating system, GPU, and simulator constraints, if
discoverable; - existing code that can be reused safely; - missing
prerequisites and major risks; - the smallest end-to-end milestone that
can be completed first; - a proposed task list with acceptance criteria.

Do not begin by generating a large amount of speculative code.

------------------------------------------------------------------------

## 1. Executive summary

NEXORA is a proposed **embodied intelligence framework for learning
reusable robotic skills from human experience, multimodal observations,
simulation, and reinforcement learning**.

The central idea is to create a pipeline in which a robot can:

1.  observe a task through video, demonstrations, and/or its own
    sensors;
2.  build a useful representation of the scene, objects, geometry, and
    task context;
3.  extract task-relevant actions and reusable skills from
    demonstrations;
4.  practice and improve those skills in a physics-based simulation
    environment;
5.  combine imitation learning and reinforcement learning to acquire
    robust policies;
6.  evaluate whether learned skills transfer to new objects, layouts,
    and conditions; and
7.  execute approved behaviours on a robot through a controlled,
    safety-aware interface.

The intended first embodiment is a **humanoid robot**, while the
software architecture should avoid unnecessary assumptions that prevent
later support for robot arms or other platforms.

NEXORA should be developed as an original project. A previous concept,
KINETIXVERSE, may be used only as high-level inspiration for the broad
reality-to-simulation and human-to-robot learning direction. NEXORA must
have its own problem definition, research questions, architecture,
interfaces, code, experiments, benchmarks, and documentation. Do not
copy its implementation or present its work as NEXORA work.

### One-sentence description

> NEXORA is a modular embodied-learning framework that turns multimodal
> task experience into reusable robotic skills, trains and evaluates
> those skills in simulation, and provides a safety-gated path toward
> robot execution.

------------------------------------------------------------------------

## 2. Vision, mission, and intended outcome

### Vision

Make it easier to teach robots useful behaviours from human experience
and allow them to improve those behaviours through structured practice
and evaluation.

### Mission

Develop a reproducible, extensible framework connecting: - multimodal
perception and scene understanding; - task and skill representation; -
human demonstration understanding; - simulation and scenario
generation; - imitation learning; - offline and online reinforcement
learning; - hierarchical control; - robustness and transfer evaluation;
and - safe robot execution.

### Intended outcome

A user or researcher should be able to provide a supported task
demonstration, process it into a task/skill representation, train or
adapt a policy in a supported simulation task, evaluate the policy
against defined baselines, and inspect the results through consistent
tools and reports.

This outcome is a target, not a claim that the system already performs
all these steps.

------------------------------------------------------------------------

## 3. Problem statement

Robotic learning systems often require carefully engineered task
environments, robot-specific demonstrations, large amounts of
interaction, and substantial integration between perception, planning,
learning, simulation, and control.

Human demonstrations contain useful task information, but translating
them into robot-executable behaviours is difficult because: - human and
robot bodies have different kinematics and dynamics; - demonstrations
may omit forces, contact states, object properties, or hidden task
constraints; - videos provide incomplete and noisy 3D information; - a
visually plausible reconstructed scene may not be physically accurate; -
policies trained in one environment may fail under changed geometry,
objects, lighting, friction, or dynamics; - learning components can be
difficult to reproduce and compare; and - simulation-to-real transfer
introduces additional uncertainty and safety requirements.

NEXORA will investigate a modular workflow for representing task
experience, learning reusable skills, and evaluating their robustness
across controlled environments.

### Scope boundary

NEXORA is not initially intended to solve general-purpose human-level
intelligence, arbitrary household manipulation, unrestricted autonomous
operation, or universal humanoid control. The first release must solve a
small, measurable task well before the project expands.

------------------------------------------------------------------------

## 4. Project principles

1.  **Skill-centric:** the primary learning output is a reusable skill
    or policy, not merely a reconstructed scene.
2.  **Modular:** perception, representation, simulation, learning,
    evaluation, and execution have explicit interfaces.
3.  **Robot-aware:** learned behaviours must respect embodiment, joint
    limits, contact constraints, and controller capabilities.
4.  **Uncertainty-aware:** estimates from video and perception must not
    be treated as exact ground truth.
5.  **Evaluation-first:** every claimed capability has a test, metric,
    or reproducible demonstration.
6.  **Simulation before hardware:** develop and validate in simulation
    before considering physical execution.
7.  **Reproducible:** experiments must record configuration, seeds, code
    version, environment, checkpoints, and metrics.
8.  **Extensible, not over-engineered:** support additional robots
    through interfaces, but do not build abstractions without a real use
    case.
9.  **Safety-gated:** hardware execution is disabled by default until
    explicitly configured and reviewed.
10. **Research integrity:** compare against meaningful baselines and
    report failures as well as successes.

------------------------------------------------------------------------

## 5. Product and research goals

### Core goals

-   Create a unified, documented pipeline from task experience to
    learned robotic skill.
-   Support video and/or demonstration inputs through replaceable
    perception components.
-   Represent scenes, objects, task steps, and skills in
    machine-readable formats.
-   Support a physics-based simulation workflow.
-   Implement at least one imitation-learning method and one
    reinforcement-learning method.
-   Support hierarchical skill execution or an equivalent reusable skill
    interface.
-   Evaluate task success, robustness, sample efficiency, and
    generalization.
-   Provide a consistent experiment and model-management workflow.
-   Establish a safe and clearly separated robot-execution interface.

### Research goals

Investigate the following questions through experiments, not
assumptions:

-   How much task-relevant information can be extracted from human
    demonstrations?
-   Which intermediate representations make skills easier to transfer
    between scenes?
-   Does demonstration-based initialization improve learning efficiency
    over reinforcement learning from scratch?
-   Can a hierarchical skill representation improve task composition or
    robustness?
-   Which forms of domain randomization or adaptation improve
    performance on held-out conditions?
-   How should uncertainty in perception and reconstruction affect
    downstream learning?

### Non-goals for the first release

-   Solving every manipulation or locomotion task.
-   Supporting every simulator, robot, camera, and learning algorithm.
-   Training a foundation model from scratch.
-   Guaranteeing sim-to-real transfer.
-   Unsupervised operation on a physical humanoid.
-   Claiming state-of-the-art performance without controlled
    comparisons.
-   Requiring a full photorealistic reconstruction pipeline before the
    first learning benchmark works.

------------------------------------------------------------------------

## 6. Recommended initial scope and decisions still requiring owner approval

The owner has expressed interest in a full framework, humanoid
embodiment, and a production-ready direction. Those are strategic
preferences, but they do not yet define the exact robot, simulator,
compute budget, or first research benchmark.

Use the following as **recommended defaults**, and confirm the
consequential choices before locking the architecture.

  -----------------------------------------------------------------------
  Decision                Recommended starting    Status
                          point                   
  ----------------------- ----------------------- -----------------------
  Project identity        NEXORA, working name    Provisional

  Overall ambition        Research-grade          Recommended
                          framework with          
                          production-minded       
                          engineering             

  Initial embodiment      Humanoid                Owner preference

  Extensibility           Robot-independent       Recommended
                          interfaces; humanoid    
                          first                   

  Learning approach       Demonstrations +        Recommended
                          imitation learning +    
                          RL; add world models    
                          only when justified     

  First task              Tabletop pick-and-place Proposed benchmark
                          with a humanoid upper   
                          body or supported       
                          manipulation platform   

  Simulator               Select after checking   Open
                          hardware, robot model   
                          availability,           
                          licensing, and          
                          maintenance             

  Robot platform          Select a specific model Open
                          only after feasibility  
                          review                  

  Compute budget          Profile available       Open
                          CPU/GPU before          
                          selecting model scale   

  Dataset                 Begin with a small,     Open
                          documented, legally     
                          usable dataset and/or   
                          recorded demonstrations 

  Deployment              Simulation-only until a Required default
                          formal hardware safety  
                          gate is passed          
  -----------------------------------------------------------------------

### Questions that must be answered before hardware-specific implementation

-   Which humanoid robot, if any, will be the target?
-   Is a physical robot available, or is the project simulation-only
    initially?
-   What operating system and GPU are available?
-   Is the project intended for a public open-source release, private
    research, or both?
-   What is the time and compute budget?
-   Is the first benchmark manipulation-only, or must it include
    locomotion and whole-body balance?

If these are unknown, proceed with a simulator-neutral core and a
clearly documented reference environment. Do not invent hardware
specifications.

------------------------------------------------------------------------

## 7. Proposed system architecture

NEXORA should be implemented as a set of cooperating modules with
explicit data contracts.

``` text
                 HUMAN EXPERIENCE / ROBOT OBSERVATIONS
                Video | Images | Demonstrations | Sensors
                                  |
                                  v
                    1. INPUT & DATA MANAGEMENT
                                  |
                                  v
                  2. PERCEPTION / WORLD REPRESENTATION
             Geometry | Objects | Poses | Relations | Uncertainty
                                  |
                                  v
                    3. TASK & SKILL UNDERSTANDING
            Task steps | Preconditions | Goals | Skill parameters
                                  |
                                  v
                     4. SIMULATION & SCENARIOS
             Robot model | Objects | Physics | Domain variation
                                  |
                                  v
                      5. LEARNING ENGINE
          Demonstrations -> Imitation -> RL -> Hierarchical skills
                                  |
                                  v
                   6. EVALUATION & GENERALIZATION
            Success | Robustness | Ablations | Held-out conditions
                                  |
                                  v
                    7. ROBOT EXECUTION ADAPTER
             Controller interface | Limits | Safety gate | Logs
```

A cross-cutting infrastructure layer should provide configuration,
logging, dataset/model versioning, experiment tracking, tests, and
documentation.

### 7.1 Input and data management

Responsibilities: - ingest supported videos, images, demonstrations, and
sensor streams; - validate formats, timestamps, coordinate conventions,
and metadata; - track provenance, permissions, and dataset versions; -
split data into train, validation, and test sets without leakage; -
provide a stable dataset API to downstream modules.

Initial output: - validated input manifest; - media and metadata
references; - calibration and coordinate metadata when available; -
quality and provenance report.

### 7.2 Perception and world representation

Responsibilities: - estimate camera parameters where required; - extract
relevant frames and visual features; - detect or segment task-relevant
objects; - estimate object and human pose where supported; - estimate
geometry or 3D structure when needed; - represent spatial relationships
and uncertainty.

Do not require full scene reconstruction for tasks that can be solved
with simpler observations. Compare a lightweight baseline with more
complex 3D methods.

Initial output should be a structured scene representation, not an
unstructured collection of model-specific tensors.

### 7.3 Task and skill understanding

Responsibilities: - represent a task as ordered or conditional steps; -
identify objects, targets, preconditions, and success conditions; -
extract candidate motion or action segments from demonstrations; -
represent skills with inputs, parameters, expected effects, and
termination conditions; - distinguish observed human motion from
robot-feasible actions.

A skill definition should identify: - skill name and version; - required
observations; - target objects or frames; - preconditions; -
parameters; - action or trajectory representation; - termination
condition; - failure conditions; - embodiment requirements.

### 7.4 Simulation and scenario engine

Responsibilities: - load the selected robot model and task assets; -
construct reproducible scenes; - configure physical properties and
contact settings; - generate controlled variations in object pose, mass,
friction, and layout; - expose reset, step, observation, and reward
interfaces; - record simulator version and environment configuration.

Simulation must be treated as an approximation. Validate important
physical assumptions and avoid presenting visual similarity as physical
accuracy.

### 7.5 Learning engine

The learning engine should be algorithm-pluggable.

Recommended progression: 1. scripted or classical baseline for the
benchmark; 2. behavioural cloning or another suitable imitation-learning
baseline; 3. reinforcement-learning baseline; 4.
demonstration-initialized or offline-RL method where data supports it;
5. hierarchical skill composition; 6. adaptation or transfer
experiments.

Do not implement every algorithm at once. Choose algorithms based on the
task, action space, data availability, and compute constraints. Explain
why each algorithm is included.

### 7.6 Evaluation and generalization

Responsibilities: - define task success precisely; - run repeated
evaluation episodes; - separate training and held-out conditions; -
report confidence intervals or suitable variability measures; - compare
against baselines; - run ablations to test which components matter; -
preserve checkpoints and experiment metadata; - produce machine-readable
and human-readable reports.

Potential metrics: - task success rate; - completion time or number of
steps; - object placement error; - grasp or contact success where
relevant; - collision and constraint violations; - recovery rate after
perturbations; - performance across held-out layouts and object
properties; - training samples and wall-clock time; - inference latency
and resource use.

### 7.7 Robot execution adapter

Responsibilities: - map policy outputs to robot-specific control
interfaces; - validate joint names, units, coordinate frames, and
control rates; - enforce position, velocity, acceleration, torque, and
workspace limits where applicable; - provide command timeouts and
communication-loss handling; - support emergency stop and safe
shutdown; - log commands, observations, and faults.

This module must remain disabled by default until a specific robot and
controller are selected and the safety gate is approved.

------------------------------------------------------------------------

## 8. Architecture and interface requirements

Avoid tight coupling between modules. Define typed schemas and version
them.

### Suggested core data objects

-   `DatasetManifest`
-   `Observation`
-   `CameraCalibration`
-   `SceneRepresentation`
-   `ObjectState`
-   `TaskDefinition`
-   `Demonstration`
-   `SkillDefinition`
-   `RobotDescription`
-   `EnvironmentConfig`
-   `EpisodeResult`
-   `ExperimentConfig`
-   `ModelArtifact`
-   `SafetyConfig`

Each object should include units, coordinate-frame conventions,
timestamps where relevant, schema version, and provenance.

### Coordinate and unit conventions

Before implementing geometry or control: - choose and document a
world-frame convention; - document camera, robot-base, end-effector, and
object frames; - use SI units internally unless a library boundary
requires conversion; - document quaternion ordering and rotation
conventions; - test conversions explicitly; - never silently mix degrees
and radians or metres and millimetres.

### API design

Prefer small, testable interfaces. For example, a simulation environment
should expose a documented lifecycle such as: - create/load; - reset
with a seed and configuration; - return observation; - step with an
action; - report termination and task metrics; - close and release
resources.

The exact interface must be adapted to the selected simulator and
learning framework rather than invented independently of them.

------------------------------------------------------------------------

## 9. Technology selection policy

The following are candidates, not mandatory dependencies. The AI agent
must check compatibility, current maintenance, hardware requirements,
and licensing before selecting them.

  --------------------------------------------------------------------------
  Area                    Candidate technologies  Selection guidance
  ----------------------- ----------------------- --------------------------
  Core language           Python; C++ for         Keep the first prototype
                          performance-critical    Python-first
                          components              

  ML framework            PyTorch                 Use unless a concrete
                                                  requirement suggests
                                                  otherwise

  3D geometry             Open3D, NumPy, SciPy    Choose based on required
                                                  geometry operations

  Visual reconstruction   COLMAP or other         Add only if the benchmark
                          maintained methods      needs reconstruction

  Simulation              Isaac Lab / Isaac Sim,  Make a documented choice
                          MuJoCo, or another      after feasibility testing
                          suitable simulator      

  Robotics middleware     ROS 2                   Add when robot integration
                                                  or message
                                                  interoperability requires
                                                  it

  Robot kinematics        Pinocchio or            Validate model and frame
                          simulator-native tools  consistency

  Experiment tracking     MLflow or Weights &     Keep a
                          Biases                  local/offline-compatible
                                                  path where possible

  Data/configuration      JSON/YAML, typed Python Version schemas and
                          models                  validate input

  Testing                 pytest and simulator    Separate unit,
                          integration tests       integration, and benchmark
                                                  tests

  Packaging               pyproject.toml and      Provide reproducible
                          lockfile                installation instructions

  CI                      GitHub Actions or       Run lint, type checks, and
                          equivalent              tests that do not require
                                                  unavailable hardware
  --------------------------------------------------------------------------

### Dependency rules

-   Do not add a library without a clear use.
-   Pin or constrain versions and record tested versions.
-   Check CUDA, driver, simulator, and Python compatibility.
-   Separate optional heavyweight dependencies from the minimal core
    installation.
-   Record licenses and redistribution restrictions for code, models,
    robot assets, and datasets.

------------------------------------------------------------------------

## 10. Recommended repository structure

Adapt this structure to the chosen stack, but preserve the separation of
concerns.

``` text
nexora/
├── README.md
├── PROJECT_CONTEXT.md
├── CONTRIBUTING.md
├── LICENSE
├── CITATION.cff
├── pyproject.toml
├── uv.lock                         # or another committed lockfile
├── .gitignore
├── .env.example
├── configs/
│   ├── system/
│   ├── robots/
│   ├── tasks/
│   ├── simulation/
│   ├── training/
│   └── evaluation/
├── docs/
│   ├── architecture/
│   ├── decisions/
│   ├── research/
│   ├── datasets/
│   ├── experiments/
│   ├── safety/
│   └── guides/
├── src/
│   └── nexora/
│       ├── core/
│       ├── data/
│       ├── perception/
│       ├── world_model/
│       ├── task_understanding/
│       ├── skills/
│       ├── simulation/
│       ├── learning/
│       │   ├── imitation/
│       │   ├── reinforcement/
│       │   └── hierarchical/
│       ├── evaluation/
│       ├── robotics/
│       ├── safety/
│       └── interfaces/
├── scripts/
│   ├── setup/
│   ├── data/
│   ├── train/
│   ├── evaluate/
│   └── demo/
├── examples/
├── benchmarks/
│   └── pick_and_place/
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── simulation/
│   └── benchmark/
├── experiments/
│   ├── configs/
│   └── README.md
└── artifacts/                       # normally ignored by Git
```

Do not create empty folders merely to make the tree look complete. Add
modules when there is an implemented responsibility.

------------------------------------------------------------------------

## 11. First benchmark: controlled pick-and-place

### Why this benchmark

Pick-and-place is a bounded task with measurable outcomes and useful
coverage of perception, object state, grasping, motion, contact,
control, and learning. It is a proposed starting benchmark, not a final
commitment to a particular humanoid or simulator.

### Initial benchmark definition

A robot must identify a target object, reach and grasp it, transport it,
and place it in a specified target region.

Start with a simplified, repeatable environment. If a full humanoid
model makes early experimentation impractical, use a manipulation test
fixture or supported arm model for pipeline validation while preserving
interfaces that can later be connected to the humanoid. Clearly label
this as a development proxy, not humanoid validation.

### Task success

Define success before training. A possible initial definition: - the
target object is grasped without prohibited collision; - the object is
moved to the target region; - the object remains within the target
tolerance for a defined settling interval; - no safety or joint-limit
violation occurs.

Set numeric tolerances only after inspecting the selected simulator,
object scale, robot model, and task geometry.

### Required baseline comparisons

At minimum compare: 1. scripted or classical baseline; 2.
imitation-learning baseline; 3. RL baseline; 4. combined
demonstration-plus-RL approach, if supported by the data and
implementation.

### Generalization splits

Evaluate separately on: - familiar training layouts; - unseen object
positions; - unseen target positions; - variations in object mass or
friction; - distractors or visual changes where relevant.

Do not use test conditions to tune the policy and then report them as
held-out results.

### Benchmark deliverables

-   task specification;
-   environment configuration;
-   robot and asset provenance;
-   baseline implementation;
-   training and evaluation scripts;
-   reproducible experiment configurations;
-   metrics and plots;
-   failure-case examples;
-   results report with limitations.

------------------------------------------------------------------------

## 12. Development roadmap and stage gates

The schedule should be revised after repository discovery and
compute/hardware assessment. Milestones are more important than calendar
estimates.

### Phase 0 --- Discovery and feasibility

**Work** - inspect repository and available assets; - confirm hardware,
operating system, GPU, simulator options, robot models, and data
rights; - review relevant literature and existing open-source systems; -
define the first task and measurable success criteria; - record key
decisions and risks.

**Exit criteria** - approved problem statement; - selected first
benchmark; - documented simulator and robot-model feasibility; - initial
architecture decision records; - reproducible development environment
plan.

### Phase 1 --- Minimal project foundation

**Work** - create package and repository structure; - establish
formatting, linting, typing, and tests; - add configuration and
structured logging; - implement core schemas and interfaces; - write
setup and quick-start documentation.

**Exit criteria** - clean installation in a fresh environment; - CI
passes; - core schemas validate; - a minimal example runs end to end.

### Phase 2 --- First simulation vertical slice

**Work** - load a simple scene and supported robot model; - reset and
step the environment; - expose observations and actions; - implement
task success and failure signals; - save and replay episode traces.

**Exit criteria** - repeatable simulation episode; - deterministic reset
behaviour to the extent supported; - documented units and frames; -
automated integration test.

### Phase 3 --- Baseline task execution

**Work** - implement a scripted or classical pick-and-place baseline; -
define metrics; - create evaluation runner; - store results and traces.

**Exit criteria** - baseline performance measured over repeated
episodes; - known failure modes documented; - evaluation can be
reproduced from a command.

### Phase 4 --- Demonstration and imitation learning

**Work** - define demonstration schema; - ingest or record permitted
demonstrations; - implement a baseline imitation method; - train,
checkpoint, and evaluate a policy; - compare against the classical
baseline.

**Exit criteria** - documented dataset provenance and split; -
repeatable training run; - checkpoint loading and inference work; -
results report includes failures and variability.

### Phase 5 --- Reinforcement learning

**Work** - select an algorithm suitable for the environment; - define
observation, action, reward, termination, and constraints; - train and
evaluate an RL baseline; - track samples, wall time, and resource use; -
compare with imitation learning.

**Exit criteria** - reproducible RL experiment; - baseline comparison; -
reward and metric sanity checks; - documented sensitivity and failure
cases.

### Phase 6 --- Combined and hierarchical learning

**Work** - investigate demonstration initialization, offline learning,
or another justified combination; - define reusable skill boundaries and
contracts; - test skill composition on a multi-step task; - run
ablations to identify the contribution of each component.

**Exit criteria** - combined method compared with individual
baselines; - skill interface documented; - at least one meaningful
ablation; - conclusions supported by recorded results.

### Phase 7 --- Robustness and transfer

**Work** - introduce controlled environment variation; - test held-out
conditions; - evaluate adaptation strategies if needed; - quantify
performance degradation and recovery.

**Exit criteria** - held-out evaluation report; - no train/test
leakage; - robustness limitations documented; - reproducible scenario
configurations.

### Phase 8 --- Robot integration readiness

**Work** - select and validate a specific robot and control stack; -
implement adapter and safety limits; - test with mock interfaces and
recorded data; - complete safety review and supervised test plan.

**Exit criteria** - robot model and frames validated; - communication
and timeout behaviour tested; - emergency-stop path verified by
qualified personnel; - explicit approval before any physical motion.

### Phase 9 --- Release hardening

**Work** - clean install and upgrade testing; - documentation and
examples; - CI and release automation; - dependency and license
review; - performance profiling; - security and safety review; - release
notes and known limitations.

**Exit criteria** - versioned release candidate; - clean-environment
reproduction; - complete test and benchmark reports; - no unresolved
critical safety or data-integrity issues.

------------------------------------------------------------------------

## 13. Testing and quality strategy

Every module should have tests appropriate to its risk and complexity.

### Unit tests

-   schema validation;
-   coordinate transforms;
-   unit conversions;
-   task-state transitions;
-   reward and termination calculations;
-   configuration validation;
-   checkpoint metadata.

### Integration tests

-   dataset to observation pipeline;
-   simulator reset/step lifecycle;
-   demonstration loader to training batch;
-   policy checkpoint to inference;
-   evaluator to report generation.

### Simulation tests

-   task success conditions;
-   collision and joint-limit checks;
-   seeded scenario reproducibility;
-   reset correctness;
-   policy behaviour under controlled perturbations.

### Regression tests

-   retain representative configurations and expected metric ranges;
-   detect unexpected performance regressions;
-   do not make tests depend on exact floating-point equality where
    inappropriate.

### Quality gates for pull requests

-   formatting and linting pass;
-   type checks pass where configured;
-   relevant tests pass;
-   new configuration is documented;
-   public interfaces are documented;
-   no secrets or large untracked artifacts are committed;
-   changes to schemas or interfaces include migration notes;
-   experiment claims include reproducible evidence.

------------------------------------------------------------------------

## 14. Experiment management and research integrity

Each experiment must record: - unique experiment identifier; - purpose
and hypothesis; - code commit; - configuration and schema versions; -
dataset and split identifiers; - simulator and asset versions; - random
seeds; - model architecture and checkpoint; - training steps and
wall-clock duration; - hardware and software environment; - metrics and
evaluation conditions; - known failures and deviations from plan.

### Experiment naming

Use readable names, for example:

`pick_place_bc_baseline_seed_001`

### Result reporting

A result report must state: - what was tested; - what was held
constant; - what changed; - number of runs or episodes; - metrics and
variability; - comparison baseline; - limitations; - whether the result
was reproduced.

Never report a single favourable run as proof of general capability.

------------------------------------------------------------------------

## 15. Data, model, licensing, and security requirements

### Data governance

-   use datasets only under their permitted terms;
-   record source, license, consent status where applicable, and
    transformations;
-   do not publish private or personally identifying recordings without
    authorization;
-   separate raw data from derived artifacts;
-   document data retention and deletion practices.

### Model and asset governance

-   record model source, version, license, and intended use;
-   record robot model and simulator asset provenance;
-   verify redistribution rights before bundling assets;
-   do not silently download or execute untrusted model code.

### Security

-   never commit API keys, passwords, access tokens, or private
    credentials;
-   provide `.env.example`, not real secrets;
-   validate external inputs and serialized files;
-   avoid unsafe deserialization;
-   pin dependencies and review security advisories;
-   document network access and telemetry.

------------------------------------------------------------------------

## 16. Safety requirements for physical robotics

Physical execution is a separate capability from simulation training.

Before enabling hardware: - identify the exact robot, firmware,
controller, and supported operating envelope; - review manufacturer
safety documentation; - verify joint, velocity, acceleration, torque,
workspace, and payload limits; - establish a physical emergency-stop
procedure; - test communication-loss and command-timeout behaviour; -
use a controlled test area and appropriate supervision; - begin with
low-risk, low-speed, restricted-range tests; - log all commands,
observations, and faults; - define abort conditions before each test.

A software stop command is not a substitute for a physical emergency
stop. Do not allow an AI agent to independently authorize unsafe
physical operation. The owner and qualified robotics personnel must
approve hardware tests.

------------------------------------------------------------------------

## 17. Documentation that must exist before a public release

-   `README.md`: what NEXORA is, status, supported setup, quick start,
    limitations.
-   `PROJECT_CONTEXT.md`: this document, updated as decisions change.
-   `docs/architecture/`: component diagram, data flow, interfaces,
    coordinate conventions.
-   `docs/decisions/`: architecture decision records.
-   `docs/research/`: literature review, research questions, baseline
    rationale.
-   `docs/datasets/`: provenance, licensing, schema, splits.
-   `docs/experiments/`: reproducibility and result reports.
-   `docs/safety/`: hardware gate, operating limits, test procedure.
-   `CONTRIBUTING.md`: development and review process.
-   `CITATION.cff`: citation metadata when appropriate.
-   `LICENSE`: chosen only after ownership and dependency licensing are
    reviewed.

------------------------------------------------------------------------

## 18. Architecture decision records

Record consequential decisions in `docs/decisions/` using a consistent
template:

``` text
# ADR-XXXX: Decision title

Status: Proposed | Accepted | Superseded
Date:
Context:
Options considered:
Decision:
Rationale:
Consequences:
Validation plan:
References:
```

Initial decisions to record: 1. first benchmark and why it is
appropriate; 2. simulator selection; 3. robot model and embodiment
strategy; 4. coordinate-frame and unit conventions; 5. data and
demonstration schema; 6. learning algorithm baselines; 7. experiment
tracking and artifact storage; 8. robot execution and safety boundary.

Do not silently change an accepted architecture decision. Create a new
ADR that supersedes it.

------------------------------------------------------------------------

## 19. Risks and mitigations

  -----------------------------------------------------------------------
  Risk                    Consequence             Mitigation
  ----------------------- ----------------------- -----------------------
  Scope too broad         No complete working     Deliver a small
                          system                  vertical slice and gate
                                                  expansion

  Simulator/hardware      Rework and blocked      Feasibility spike
  incompatibility         integration             before committing

  Poor demonstration      Unstable imitation      Data validation,
  quality                 learning                quality reports,
                                                  baseline comparisons

  Perception uncertainty  Incorrect scene or task Represent uncertainty
                          assumptions             and test simpler
                                                  baselines

  Reward design problems  Reward hacking or       Task metrics
                          unintended behaviour    independent of reward;
                                                  inspect trajectories

  Sim-to-real gap         Failure on hardware     Treat transfer as a
                                                  separate research stage

  Compute constraints     Training becomes        Profile early; start
                          infeasible              with small tasks and
                                                  models

  Data licensing problems Cannot distribute       Track provenance and
                          project                 licenses from the
                                                  beginning

  Weak research novelty   Unsupported claims      Literature review and
                                                  honest positioning

  Unsafe robot commands   Equipment damage or     Hardware gate, limits,
                          injury                  supervision, emergency
                                                  stop

  Fragile dependencies    Setup failures          Lockfiles,
                                                  compatibility matrix,
                                                  clean-install tests
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## 20. Definition of done

NEXORA should not be described as complete merely because a repository
or architecture diagram exists.

### Minimum credible research-grade release

-   a clean, installable repository;
-   documented architecture and interfaces;
-   one complete benchmark workflow;
-   at least one classical or scripted baseline;
-   at least one imitation-learning baseline;
-   at least one RL baseline, if feasible for the selected task;
-   reproducible training and evaluation commands;
-   machine-readable experiment records;
-   held-out-condition evaluation;
-   tests for core modules;
-   documentation of limitations and known failures;
-   clear separation between simulation claims and hardware claims.

### Production-minded release expectations

In addition to the above: - versioned APIs and configuration schemas; -
dependency and asset provenance; - automated CI; - structured logs and
error handling; - reproducible environment setup; - model and experiment
artifact management; - resource and latency profiling; - safety review
for any hardware adapter; - release and rollback procedure.

"Production-ready" must be defined for a specific deployment
environment. A research framework can be engineered with production
discipline without claiming that it is ready for unsupervised real-world
deployment.

------------------------------------------------------------------------

## 21. How an AI agent should execute the project

Work in short, reviewable cycles.

### Cycle A --- Understand

-   inspect relevant files;
-   identify the current milestone;
-   read the relevant ADRs and tests;
-   state assumptions and blockers.

### Cycle B --- Plan

-   define one small outcome;
-   list files/modules to change;
-   specify acceptance tests;
-   identify risks and dependencies.

### Cycle C --- Implement

-   make the smallest coherent change;
-   avoid unrelated refactors;
-   keep interfaces documented;
-   add tests with the implementation.

### Cycle D --- Verify

-   run formatting, linting, type checks, and relevant tests;
-   run a small end-to-end example where possible;
-   report exact commands and outcomes;
-   distinguish skipped tests from passing tests.

### Cycle E --- Document

-   update README or module documentation;
-   record decisions;
-   record experiment metadata;
-   update this context document only when project-level facts change.

### Required status format after each substantial task

``` text
Task:
Status: Complete | Partial | Blocked
Changes made:
Files changed:
Commands run:
Tests passed:
Tests failed or skipped:
Evidence / artifacts:
Known limitations:
Next recommended task:
Owner decisions required:
```

### Rules for incomplete environments

If the required GPU, simulator, robot model, dataset, or hardware is
unavailable: - do not fake the result; - implement a mock or CPU-sized
test only if it provides meaningful validation; - label the test as a
mock or reduced test; - document what remains unverified; - ask for the
missing prerequisite only when it blocks the next meaningful step.

### Rules for code generation

-   inspect existing code before replacing it;
-   do not overwrite user work without explaining the change;
-   avoid placeholder functions that silently return success;
-   avoid hard-coded machine-specific paths;
-   use configuration for task, robot, and simulator settings;
-   provide helpful errors for unsupported configurations;
-   do not commit generated checkpoints, datasets, or large media unless
    explicitly required;
-   ensure every claimed command actually exists and works.

------------------------------------------------------------------------

## 22. First implementation sprint

The first sprint should prove that the project can be built and
tested---not attempt to implement the entire research vision.

### Sprint objective

Create a clean NEXORA foundation and a minimal, reproducible simulation
task skeleton.

### Tasks

1.  Inspect machine and repository environment.
2.  Confirm Python version and package-management approach.
3.  Compare simulator candidates against available hardware and robot
    assets.
4.  Create the package skeleton and CI.
5.  Implement configuration loading and validation.
6.  Define versioned core schemas for task, observation, robot, and
    episode result.
7.  Implement a minimal environment adapter interface.
8.  Add a mock environment test if the real simulator is not yet
    installed.
9.  Add a small example that resets the environment, steps once, and
    reports an episode result.
10. Write setup, architecture, and benchmark decision notes.

### Sprint acceptance criteria

-   a fresh environment can install the minimal package;
-   lint and unit tests run;
-   configuration validation catches invalid input;
-   the environment interface is documented;
-   a minimal example runs with the selected real simulator or is
    clearly labelled as a mock;
-   the next milestone is supported by a written feasibility decision.

Do not start large-scale model training in this sprint.

------------------------------------------------------------------------

## 23. Suggested commands and developer experience

The final commands depend on the selected package and simulator. Aim for
a consistent interface similar to:

``` bash
# Install the core project
python -m pip install -e ".[dev]"

# Run quality checks
pytest
ruff check .
ruff format --check .

# Validate configuration
nexora config validate --config configs/tasks/pick_and_place.yaml

# Run a minimal environment smoke test
nexora env smoke-test --config configs/tasks/pick_and_place.yaml

# Train a baseline
nexora train --config configs/training/bc_baseline.yaml

# Evaluate a checkpoint
nexora evaluate --config configs/evaluation/pick_and_place.yaml \
  --checkpoint path/to/checkpoint

# Generate a report
nexora report --experiment-id EXPERIMENT_ID
```

These are desired command patterns, not existing commands. Implement and
document them before telling users they are available.

------------------------------------------------------------------------

## 24. Literature review and prior-art requirements

Before making novelty claims, conduct a structured review of: - learning
from human demonstrations; - imitation learning and behavioural
cloning; - offline and online reinforcement learning; - hierarchical
reinforcement learning and skill representations; - visual robotics and
3D scene understanding; - robot manipulation and contact-rich control; -
sim-to-real transfer and domain randomization; - humanoid whole-body
control, where relevant; - existing open-source embodied-AI and
robot-learning frameworks.

For each relevant work, record: - citation and publication date; -
problem addressed; - method; - robot/task and evaluation setup; -
strengths and limitations; - what NEXORA may reuse conceptually; - how
NEXORA differs, if a defensible difference exists.

Use authoritative papers, official project documentation, and
reproducible implementations. Verify current repository status and
licenses. Do not equate combining existing components with a novel
algorithm. A contribution may be an integration, benchmark, dataset,
engineering framework, or method---but label it accurately.

------------------------------------------------------------------------

## 25. Naming and public identity

NEXORA is a provisional working name. Before publishing: - check package
and repository name availability; - check domain and social-handle
availability if needed; - search trademarks in relevant jurisdictions; -
check for confusingly similar robotics or AI projects; - choose a
license and citation identity.

Do not spend significant engineering time on branding before the first
technical milestone is validated.

------------------------------------------------------------------------

## 26. Current project status at document creation

The following is the honest baseline for this handoff:

  -----------------------------------------------------------------------
  Item                                Status
  ----------------------------------- -----------------------------------
  Project concept                     Proposed

  Working name                        NEXORA, provisional

  High-level vision                   Drafted

  Architecture                        Proposed, not validated

  First benchmark                     Proposed pick-and-place

  Robot model                         Not selected

  Simulator                           Not selected

  Dataset                             Not selected

  Learning algorithms                 Candidate families identified;
                                      exact baselines not selected

  Repository implementation           Not established by this document

  Trained models                      None established

  Benchmark results                   None established

  Physical robot validation           None established

  Production readiness                Not established
  -----------------------------------------------------------------------

Any AI agent continuing this project must update this table only when
there is verifiable evidence.

------------------------------------------------------------------------

## 27. Final instruction to the next AI

Your job is not to simply produce code that looks impressive. Your job
is to help build a coherent, testable, reproducible, and scientifically
honest robotics framework.

Start by discovering the actual environment and confirming the first
benchmark. Then build one working end-to-end slice. Keep the owner
informed about consequential decisions. Use evidence for every
completion claim. Expand only when the current stage has passed its
acceptance criteria.

**The guiding priority is: a small working system with measurable
results is more valuable than a large architecture that has never been
executed.**
