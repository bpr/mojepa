"""Planning with a trained `ActionJEPA` (`mojepa.planning`).

A `Planner` looks for the actions that lead to a goal by trying many in the
model's imagination: it draws sequences of actions, has the model predict
where each leads, keeps those whose predicted representations are nearest
to the goal's, and draws the next ones around them. After some rounds the
agent takes the first action, and plans again from what it then observes.

`evaluate_planning()` counts how often that takes the dot of the two-rooms
world to its goal, and `evaluate_unroll()` measures how far predictions
drift from what really happens. These are the planners and the evaluations
of `eb_jepa/planning.py`.
"""

from std.math import align_up, exp, sqrt

from minigrad import DT, Tensor, TensorError
from minigrad.jit import MiniJit

from .ac_video_jepa import ActionJEPA, PositionHead
from .augment import Random
from .modes import eval_mode
from .two_rooms import RoomsEnv, TwoRooms, Vec2, normalize_video

comptime _HORIZON_STEP = 30
"""The model unrolls a multiple of this many actions, so that there are only
a few graphs to capture although an episode's end draws nearer."""


@fieldwise_init
struct PlannerKind(Equatable, TrivialRegisterPassable, Writable):
    """How the next actions are drawn from the best ones."""

    var _value: Int

    comptime MPPI = Self(0)
    """Model predictive path integral control: around the average of the
    best sequences weighted by their costs. The plan is one of the best
    sequences of the last round."""
    comptime CEM = Self(1)
    """The cross-entropy method: around the average of the best sequences.
    The plan is the last average."""

    @staticmethod
    def named(name: String) raises TensorError -> Self:
        """Finds a kind by eb_jepa's name for it.

        Args:
            name: `mppi` or `cem`.

        Returns:
            The kind.

        Raises:
            TensorError: If there is none of that name.
        """
        match name:
            case "mppi":
                return Self.MPPI
            case "cem":
                return Self.CEM
            case _:
                raise TensorError(.value, t"no planner '{name}': mppi or cem")


struct PlannerConfig(Copyable):
    """The settings of a planner, by default those of eb_jepa's
    `planning_mppi.yaml`; its `planning_cem.yaml` differs in `kind` only."""

    var kind: PlannerKind
    """How the next actions are drawn."""
    var horizon: Int
    """How many actions to plan, unless fewer are left."""
    var rounds: Int
    """How often to draw sequences."""
    var samples: Int
    """How many sequences to draw each time."""
    var elites: Int
    """How many of them count as the best."""
    var std: Float64
    """The standard deviation of the first round's actions, around 0. The
    default is right for `MPPI`, and eb_jepa has 1.5 for `CEM`."""
    var max_norm: Float64
    """The greatest length of an action that `CEM` tries. As in eb_jepa,
    `MPPI` has no limit."""
    var temperature: Float64
    """How much more a better sequence counts for `MPPI`: its weight is
    proportional to `exp(-temperature * cost)`."""

    def __init__(out self, kind: PlannerKind = PlannerKind.MPPI):
        """Creates the default settings.

        Args:
            kind: How the next actions are drawn (defaults to `MPPI`).
        """
        self.kind = kind
        self.horizon = 90
        self.rounds = 20
        self.samples = 200
        self.elites = 20
        self.std = 1.5 if kind == PlannerKind.CEM else 2.0
        self.max_norm = 2.45
        self.temperature = 0.005


@fieldwise_init
struct Plan(Copyable):
    """What a planner found."""

    var actions: List[Vec2]
    """The actions, of which the agent should take the first."""
    var costs: List[Float64]
    """The least cost of each round."""


@fieldwise_init
struct Fit(Copyable):
    """The distribution to draw the next sequences of actions from."""

    var mean: List[Vec2]
    """The mean of each action."""
    var std: List[Vec2]
    """The standard deviation of each action."""
    var elites: List[Int]
    """The best sequences, best first."""
    var weights: List[Float64]
    """How much each of them counts, with a sum of 1."""


def fit_elites(
    sequences: List[List[Vec2]], costs: List[Float64], config: PlannerConfig
) raises TensorError -> Fit:
    """Fits a normal distribution to the best sequences of actions.

    Args:
        sequences: The sequences, all of the same length.
        costs: The cost of each.
        config: The planner's settings.

    Returns:
        The distribution. For `CEM` the variance is the unbiased one.

    Raises:
        TensorError: If there are fewer sequences than elites, or fewer than 2
            elites, or a different number of costs.
    """
    var k = config.elites
    if len(costs) != len(sequences) or not 2 <= k <= len(costs):
        raise TensorError(
            .shape,
            (
                t"fit_elites: {k} elites of {len(sequences)} sequences with"
                t" {len(costs)} costs"
            ),
        )
    var order = [i for i in range(len(costs))]
    # A cost that is not a number comes last.
    sort(
        order,
        lambda (a: Int, b: Int) {imm} -> Bool: costs[a] < costs[b]
        or (costs[a] == costs[a] and costs[b] != costs[b]),
    )
    order.shrink(k)
    var weighted = config.kind == PlannerKind.MPPI
    var weights = List[Float64](length=k, fill=1.0 / Float64(k))
    if weighted:
        var sum = 0.0
        for i in range(k):
            var worse = costs[order[i]] - costs[order[0]]
            weights[i] = exp(-config.temperature * worse)
            sum += weights[i]
        for ref w in weights:
            w /= sum
    var steps = len(sequences[0])
    var mean = List[Vec2](length=steps, fill=Vec2(0.0))
    var std = List[Vec2](length=steps, fill=Vec2(0.0))
    for t in range(steps):
        for i in range(k):
            mean[t] += sequences[order[i]][t] * weights[i]
        for i in range(k):
            var d = sequences[order[i]][t] - mean[t]
            std[t] += d * d * weights[i]
        if not weighted:
            std[t] *= Float64(k) / Float64(k - 1)
        std[t] = sqrt(std[t])
    return Fit(mean^, std^, order^, weights^)


struct Planner(Movable):
    """Finds actions that lead to a goal, for one model.

    It captures the model's computation in its first rounds and replays it
    after that. So make another planner after the model has been trained
    further.
    """

    var config: PlannerConfig
    """The settings."""
    var _random: Random
    """Draws the actions."""
    var _jits: Dict[String, MiniJit]
    """The captured computations, by the numbers of sequences and of
    actions."""

    def __init__(out self, config: PlannerConfig, *, seed: Int = 0):
        """Creates a planner.

        Args:
            config: The settings.
            seed: Determines the actions it tries (defaults to 0).
        """
        self.config = config.copy()
        self._random = Random(seed)
        self._jits = Dict[String, MiniJit]()

    def plan(
        mut self,
        model: ActionJEPA,
        start: Tensor,
        goal: Tensor,
        steps_left: Int,
    ) raises TensorError -> Plan:
        """Plans the next actions.

        Args:
            model: The model, the same one on every call.
            start: The representation of what the agent observes now,
                `(1, features)`.
            goal: The representation of the goal, `(1, features)`.
            steps_left: How many actions the agent can still take. It plans
                no further.

        Returns:
            The plan.

        Raises:
            TensorError: If the settings or `steps_left` make no sense, or the
                shapes do not fit.
        """
        ref c = self.config
        var length = min(c.horizon, steps_left)
        if length < 1 or c.rounds < 1:
            raise TensorError(
                .value, t"Planner: {length} actions in {c.rounds} rounds"
            )
        var mean = List[Vec2](length=length, fill=Vec2(0.0))
        var std = List[Vec2](length=length, fill=Vec2(c.std))
        var best = List[Float64](capacity=c.rounds)
        var chosen = List[Vec2]()
        for r in range(c.rounds):
            var sequences = List[List[Vec2]](capacity=c.samples)
            for _ in range(c.samples):
                var actions = List[Vec2](capacity=length)
                for t in range(length):
                    var noise = Vec2(
                        self._random.normal(), self._random.normal()
                    )
                    var action = mean[t] + std[t] * noise
                    if c.kind == PlannerKind.CEM:
                        action = _clip(action, c.max_norm)
                    actions.append(action)
                sequences.append(actions^)
            var costs = self.costs(model, start, goal, sequences)
            var fit = fit_elites(sequences, costs, c)
            best.append(costs[fit.elites[0]])
            if r == c.rounds - 1 and c.kind == PlannerKind.MPPI:
                var pick = _choose(fit.weights, self._random)
                chosen = sequences[fit.elites[pick]].copy()
            elif r == c.rounds - 1:
                chosen = fit.mean.copy()
            mean = fit.mean.copy()
            std = fit.std.copy()
        return Plan(chosen^, best^)

    def costs(
        mut self,
        model: ActionJEPA,
        start: Tensor,
        goal: Tensor,
        sequences: List[List[Vec2]],
    ) raises TensorError -> List[Float64]:
        """Predicts how far from the goal each sequence of actions leads.

        Args:
            model: The model, the same one on every call.
            start: The representation before the first action,
                `(1, features)`.
            goal: The representation of the goal, `(1, features)`.
            sequences: The sequences, all of the same length.

        Returns:
            For each, the mean squared difference between the goal and the
            representation, added up over `start` and the prediction after
            every action.

        Raises:
            TensorError: If there are no actions, or the shapes do not fit.
        """
        var n = len(sequences)
        var length = len(sequences[0]) if n > 0 else 0
        if length == 0:
            raise TensorError(.value, t"Planner: {n} sequences of no actions")
        # Actions of 0 fill up the last ones, and do not count.
        var steps = align_up(length, _HORIZON_STEP)
        if length <= self.config.horizon:
            steps = min(steps, self.config.horizon)
        var values = List[Float64](length=n * 2 * steps, fill=0.0)
        for i in range(n):
            for t in range(length):
                values[2 * i * steps + t] = sequences[i][t][0]
                values[(2 * i + 1) * steps + t] = sequences[i][t][1]
        var counts = [1.0 if t <= length else 0.0 for t in range(steps + 1)]
        var at = model.rnn.weight_ih.device()
        var key = String(t"{n} x {steps}")
        var jit = self._jits.pop(key, MiniJit())
        # A list, because a replay writes to the tensors of the last call.
        var out = jit(
            lambda (xs: List[Tensor]) raises TensorError {imm} -> List[
                Tensor
            ]: _costs(model, xs),
            [
                start.to(at).realize(),
                goal.to(at).realize(),
                Tensor.from_list(values, [n, 2, steps], DT.float32).to(at),
                Tensor.from_list(counts, [steps + 1], DT.float32).to(at),
            ],
        )[0].tolist()
        self._jits[key] = jit^
        return out^


def _costs(
    model: ActionJEPA, xs: List[Tensor]
) raises TensorError -> List[Tensor]:
    """`Planner.costs()` for the start, the goal, the actions `(N, 2, T)`,
    and a weight for each of the `T + 1` representations."""
    # As with `model.unroll()`, but each state is compared with the goal while
    # it is still in the processor's cache.
    var n = xs[2].shape()[0]
    var h = xs[0].expand(n, xs[0].shape()[1])
    var distances: List[Tensor] = [(h - xs[1]).square().mean(1)]
    for t in range(xs[2].shape()[2]):
        h = model.predict(h, xs[2].select(2, t))
        distances.append((h - xs[1]).square().mean(1))
    return [(Tensor.stack(distances, 1) * xs[3]).sum(1)]


def _clip(action: Vec2, max_norm: Float64) -> Vec2:
    """Shortens an action to at most `max_norm`, as eb_jepa does."""
    var norm = sqrt((action * action).reduce_add())
    return action * (min(norm, max_norm) / (norm + 1e-6))


def _choose(weights: List[Float64], mut random: Random) -> Int:
    """Draws an index with probabilities that add up to 1."""
    var left = random.uniform()
    for i in range(len(weights) - 1):
        left -= weights[i]
        if left < 0.0:
            return i
    return len(weights) - 1


# ---- evaluation


@fieldwise_init
struct PlanningEvaluation(Copyable):
    """How well planning reaches goals."""

    var distances: List[Float64]
    """How far from its goal the dot was at the end of each episode, in
    pixels."""
    var success_rate: Float64
    """The fraction of episodes that ended less than
    `RoomsEnv.REACHED` from the goal."""

    def mean_distance(self) -> Float64:
        """Averages the distances.

        Returns:
            The mean of `distances`.
        """
        return _mean(self.distances)


def evaluate_planning(
    model: ActionJEPA,
    rooms: TwoRooms,
    config: PlannerConfig,
    *,
    episodes: Int = 20,
    steps: Int = 200,
    seed: Int = 0,
) raises TensorError -> PlanningEvaluation:
    """Has an agent that plans move the dot to goals in the other room.

    As in eb_jepa, an episode does not stop at the goal: it succeeds if the
    dot is there after all steps.

    Args:
        model: The model.
        rooms: The world.
        config: The planner's settings.
        episodes: The number of episodes (defaults to 20).
        steps: The number of actions in each (defaults to 200).
        seed: Determines the episodes and the actions tried (defaults to 0).

    Returns:
        How the episodes ended.

    Raises:
        TensorError: If the settings make no sense.
    """
    if episodes < 1 or steps < 1:
        raise TensorError(
            .value, t"evaluate_planning: {episodes} episodes of {steps} steps"
        )
    var env = RoomsEnv(rooms.copy(), seed=seed)
    var planner = Planner(config, seed=seed)
    var at = model.rnn.weight_ih.device()
    var distances = List[Float64](capacity=episodes)
    var successes = 0
    with eval_mode():
        for _ in range(episodes):
            env.reset()
            var goal = model.encode(env.observe_goal().to(at)).select(1, 0)
            goal = goal.realize()
            for step in range(steps):
                var start = model.encode(env.observe().to(at)).select(1, 0)
                var plan = planner.plan(model, start, goal, steps - step)
                env.step(plan.actions[0])
            distances.append(env.distance())
            successes += Int(env.reached())
    return PlanningEvaluation(
        distances^, Float64(successes) / Float64(episodes)
    )


@fieldwise_init
struct UnrollEvaluation(Copyable):
    """How far predictions are from what happens, by the number of actions
    before them: entry 0 is of the observation they start from."""

    var states: List[Float64]
    """The mean squared error of the representations."""
    var positions: List[Float64]
    """The mean squared error of the positions that a `PositionHead` finds
    in the predictions, in normalized units."""


def evaluate_unroll(
    model: ActionJEPA,
    head: PositionHead,
    rooms: TwoRooms,
    *,
    batches: Int = 4,
    batch_size: Int = 4,
    seed: Int = 0,
) raises TensorError -> UnrollEvaluation:
    """Predicts trajectories from their first observation and their actions.

    Args:
        model: The model.
        head: Finds positions in representations.
        rooms: The world, whose `sample_steps` is the length of the
            trajectories.
        batches: The number of batches (defaults to 4).
        batch_size: The trajectories in each (defaults to 4).
        seed: Determines the trajectories (defaults to 0).

    Returns:
        The errors, averaged over the trajectories.

    Raises:
        TensorError: If the settings make no sense.
    """
    var t = rooms.sample_steps
    if batches < 1 or t < 2:
        raise TensorError(
            .value, t"evaluate_unroll: {batches} batches of {t} observations"
        )
    var random = Random(seed)
    var at = model.rnn.weight_ih.device()
    var states = List[Float64](length=t, fill=0.0)
    var positions = List[Float64](length=t, fill=0.0)
    with eval_mode():
        for _ in range(batches):
            var batch = rooms.batch(batch_size, random)
            var truth = model.encode(normalize_video(batch.video.to(at)))
            var first = truth.slice(1, 0, 1)
            # The last action leads to an observation that is not there.
            var ahead = model.unroll(
                first.select(1, 0), batch.actions.to(at).slice(2, 0, t - 1)
            )
            var all = Tensor.cat([first, ahead], 1)
            var found = head(all)
            var read: List[Tensor] = [
                (all - truth).square().mean(0, 2),
                (found - batch.locations.to(at)).square().mean(0, 2),
            ]
            Tensor.realize_all(read)
            var a = read[0].tolist()
            var b = read[1].tolist()
            for i in range(t):
                states[i] += a[i] / Float64(batches)
                positions[i] += b[i] / Float64(batches)
    return UnrollEvaluation(states^, positions^)


def _mean(values: List[Float64]) -> Float64:
    """The average of `values`, 0 if there are none."""
    var sum = 0.0
    for v in values:
        sum += v
    return sum / Float64(max(len(values), 1))
