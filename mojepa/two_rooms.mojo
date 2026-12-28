"""The two-rooms world and its data (`mojepa.two_rooms`).

A dot moves in a square divided by a vertical wall, which has a door. An
action is a displacement. An observation has two channels, an image of the
dot and an image of the walls. The task is to get the dot to a goal in the
other room, and what makes it hard is that the way leads through the door.

`TwoRooms` has the rules: it draws layouts and trajectories, moves dots, and
renders them, making training data as it goes. `RoomsEnv` is one dot that an
agent moves. These are `WallDataset`, `DotWall`, and `Normalizer` of
`eb_jepa/datasets/two_rooms`, whose data come from
[PLDM](https://arxiv.org/abs/2502.14819).

Positions are `(x, y)` in pixels, with `y` pointing down.
"""

from std.math import acos, clamp, copysign, cos, exp, log, pi, sin, sqrt

from minigrad import DT, Tensor, TensorError

from .augment import Random

comptime Vec2 = SIMD[.float64, 2]
"""A position or a displacement, `(x, y)`."""

comptime LOCATION_MEAN = Vec2(31.5863, 32.0618)
"""The mean position in eb_jepa's data."""
comptime LOCATION_STD = Vec2(16.1025, 16.1353)
"""The standard deviation of the positions in eb_jepa's data."""


# ---- normalization


def normalize_location(at: Vec2) -> Vec2:
    """Scales a position to mean 0 and standard deviation 1.

    Args:
        at: The position in pixels.

    Returns:
        The normalized position.
    """
    return (at - LOCATION_MEAN) / (LOCATION_STD + 1e-6)


def unnormalize_location(at: Vec2) -> Vec2:
    """Turns a normalized position into pixels.

    Args:
        at: The normalized position.

    Returns:
        The position in pixels.
    """
    return at * LOCATION_STD + LOCATION_MEAN


def location_mse_scale() -> Float64:
    """Computes the factor from a mean squared error of normalized
    positions to one in square pixels, by the mean of both scales.

    Returns:
        The factor.
    """
    var scale = (LOCATION_STD[0] + LOCATION_STD[1]) / 2.0
    return scale * scale


def normalize_video(video: Tensor) raises TensorError -> Tensor:
    """Scales every channel of every observation to the range 0 to 1, then
    to mean 0 and standard deviation 1 over eb_jepa's data.

    Args:
        video: The observations, `(B, 2, T, H, W)`, of any element type.

    Returns:
        The normalized observations, in `float32`.

    Raises:
        TensorError: If the shape of `video` does not fit.
    """
    var s = video.shape()
    if len(s) != 5 or s[1] != 2:
        raise TensorError(
            .shape,
            t"normalize_video: observations of shape {s}, not (B, 2, T, H, W)",
        )
    var x = video.cast(DT.float32)
    x = x - x.min(3, 4, keepdim=True)
    x = x / (x.max(3, 4, keepdim=True) + 1e-6)
    var mean = Tensor.from_list([0.0026, 0.0989], [2, 1, 1, 1], DT.float32)
    var std = Tensor.from_list(
        [0.0369 + 1e-6, 0.2986 + 1e-6], [2, 1, 1, 1], DT.float32
    )
    return (x - mean.to(x.device())) / std.to(x.device())


# ---- the world


@fieldwise_init
struct Layout(Equatable, TrivialRegisterPassable, Writable):
    """Where the wall and its door are."""

    var wall: Int
    """The x coordinate of the middle of the wall."""
    var door: Int
    """The y coordinate of the middle of the door."""


@fieldwise_init
struct Trajectory(Copyable):
    """A walk of a dot, before anything stops it."""

    var start: Vec2
    """The first position."""
    var actions: List[Vec2]
    """The displacements."""


@fieldwise_init
struct RoomsBatch(Copyable):
    """Some parts of trajectories."""

    var video: Tensor
    """The observations, `(B, 2, T, side, side)`, in `uint8`. See
    `normalize_video()`."""
    var actions: Tensor
    """The action after each observation, `(B, 2, T)`, in pixels."""
    var locations: Tensor
    """The dot's position in each observation, `(B, T, 2)`, normalized."""
    var layouts: List[Layout]
    """The layout of each trajectory."""


struct TwoRooms(Copyable):
    """The rules of the world and of its data, by default those of
    eb_jepa's `two_rooms/data_config.yaml`."""

    var side: Int
    """The height and the width of the world."""
    var border: Int
    """The outer walls are at `border - 1` and `side - border`."""
    var wall_width: Int
    """The thickness of the wall between the rooms, an odd number."""
    var door_space: Int
    """How far the door reaches to each side of its middle."""
    var wall_padding: Int
    """A random wall is at least this far from the edges."""
    var door_padding: Int
    """A random door is at least this far from the edges."""
    var fixed: Optional[Layout]
    """The layout of every trajectory, if they do not differ."""
    var dot_std: Float64
    """The standard deviation of the dot, a normal distribution's bell."""
    var step_mean: Float64
    """The mean length of an action."""
    var step_std: Float64
    """The standard deviation of the length, before the limits."""
    var step_min: Float64
    """The least length of an action."""
    var step_max: Float64
    """The greatest length of an action."""
    var angle_noise: Float64
    """How much the direction changes from one action to the next: the
    inverse of the concentration of a von Mises distribution."""
    var cross_wall_rate: Float64
    """The fraction of trajectories made to pass the door."""
    var walk_steps: Int
    """The positions of a whole trajectory."""
    var sample_steps: Int
    """The consecutive observations taken from each."""

    def __init__(out self):
        """Creates the default rules."""
        self.side = 65
        self.border = 5
        self.wall_width = 3
        self.door_space = 4
        self.wall_padding = 20
        self.door_padding = 10
        self.fixed = None
        self.dot_std = 1.3
        self.step_mean = 1.0
        self.step_std = 0.4
        self.step_min = 0.2
        self.step_max = 1.8
        self.angle_noise = 0.2
        self.cross_wall_rate = 0.35
        self.walk_steps = 91
        self.sample_steps = 17

    def low(self) -> Float64:
        """Finds the outer wall on the left and at the top.

        Returns:
            Its coordinate.
        """
        return Float64(self.border - 1)

    def high(self) -> Float64:
        """Finds the outer wall on the right and at the bottom.

        Returns:
            Its coordinate.
        """
        return Float64(self.side - self.border)

    def wall_sides(self, layout: Layout) -> Vec2:
        """Finds the sides of the wall between the rooms.

        Args:
            layout: The layout.

        Returns:
            The x coordinates of its left and its right side.
        """
        var half = self.wall_width // 2
        return Vec2(Float64(layout.wall - half), Float64(layout.wall + half))

    def door_sides(self, layout: Layout) -> Vec2:
        """Finds the ends of the door.

        Args:
            layout: The layout.

        Returns:
            The y coordinates of its upper and its lower end.
        """
        return Vec2(
            Float64(layout.door - self.door_space),
            Float64(layout.door + self.door_space),
        )

    # ---- movement

    def walk(self, at: Vec2, action: Vec2, layout: Layout) -> Vec2:
        """Moves a dot by the rule of the training data: an action that
        would hit a wall does nothing.

        Args:
            at: The position.
            action: The displacement.
            layout: The layout.

        Returns:
            The next position.
        """
        var next = at + action
        if self._meets_border(at, next) or self._meets_door_frame(
            at, next, layout
        ):
            return at
        var x = self.wall_sides(layout)
        var was_inside = x[0] <= at[0] <= x[1]
        var is_inside = x[0] <= next[0] <= x[1]
        var jumps = (at[0] < x[0] and next[0] > x[1]) or (
            at[0] > x[1] and next[0] < x[0]
        )
        if was_inside == is_inside and not jumps:
            return next
        # Then both sides it crosses must be crossed at the door.
        for side in range(2):
            if (at[0] - x[side]) * (next[0] - x[side]) < 0.0:
                var y = _crossing(at, next, 0, x[side])
                if not self._at_door(y, layout):
                    return at
        return next

    def bump(self, at: Vec2, action: Vec2, layout: Layout, noise: Vec2) -> Vec2:
        """Moves a dot by the rule of the environment: an action that would
        hit a wall takes the dot there, and it bounces off a little.

        A move straight along an axis is handled as the limit of others.
        (eb_jepa divides by zero there, and a dot that moves straight at a
        wall from above or below gets NaN for a position.)

        Args:
            at: The position.
            action: The displacement.
            layout: The layout.
            noise: How far to bounce in x and in y. In the direction away
                from the wall, only the size counts. eb_jepa draws both
                from a normal distribution of standard deviation 0.5.

        Returns:
            The next position.
        """
        var next = at + action
        var x = self.wall_sides(layout)
        var door = self.door_sides(layout)
        # The ends of the door, from inside.
        for end in range(2):
            var outward = 1.0 if end == 1 else -1.0
            if (
                (at[1] - door[end]) * outward
                < 0.0
                < (next[1] - door[end]) * outward
            ):
                var hit = _crossing(at, next, 1, door[end])
                if x[0] <= hit <= x[1]:
                    return Vec2(
                        hit + noise[0], door[end] - outward * abs(noise[1])
                    )
        # The four walls of the room the dot is in.
        var in_left_room = Float64(layout.wall) > at[0]
        var low = Vec2(self.low() if in_left_room else x[1], self.low())
        var high = Vec2(x[0] if in_left_room else self.high(), self.high())
        var best: Optional[Vec2] = None
        var least = 0.0
        # Near a corner the move may meet two walls. The first hit counts.
        for axis in range(2):
            for far in range(2):
                var wall = (high if far == 1 else low)[axis]
                if _sign(at[axis] - wall) * _sign(next[axis] - wall) > 0.0:
                    continue
                var along = _crossing(at, next, axis, wall)
                var between = axis == 0 and (far == 1) == in_left_room
                if between and self._at_door(along, layout):
                    continue
                var hit = Vec2(along, wall) if axis == 1 else Vec2(wall, along)
                var distance = _length(hit - at)
                if not best or distance <= least:
                    var away = _sign(at[axis] - wall) * abs(noise[axis])
                    var bounce = noise
                    bounce[axis] = away
                    best = hit + bounce
                    least = distance
                break
        guard case .some(landed) = best else:
            return next
        # The bounce must not lead through another wall.
        var out = landed
        for axis in range(2):
            if out[axis] <= low[axis]:
                out[axis] = low[axis] + 0.3
            if out[axis] >= high[axis]:
                out[axis] = high[axis] - 0.3
        return out

    def _at_door(self, y: Float64, layout: Layout) -> Bool:
        """Whether the wall is open at `y`."""
        var door = self.door_sides(layout)
        return door[0] <= y <= door[1]

    def _meets_border(self, at: Vec2, next: Vec2) -> Bool:
        """Whether a move touches or crosses an outer wall's line."""
        for axis in range(2):
            for far in range(2):
                var wall = self.high() if far == 1 else self.low()
                if _sign(at[axis] - wall) * _sign(next[axis] - wall) <= 0.0:
                    return True
        return False

    def _meets_door_frame(self, at: Vec2, next: Vec2, layout: Layout) -> Bool:
        """Whether a move from within the door hits one of its ends."""
        var x = self.wall_sides(layout)
        var door = self.door_sides(layout)
        for end in range(2):
            var outward = 1.0 if end == 1 else -1.0
            if (
                (at[1] - door[end]) * outward
                < 0.0
                < (next[1] - door[end]) * outward
            ):
                if x[0] < _crossing(at, next, 1, door[end]) < x[1]:
                    return True
        return False

    # ---- trajectories

    def draw_layout(self, mut random: Random) -> Layout:
        """Draws a layout, unless it is fixed.

        Args:
            random: The generator.

        Returns:
            The layout.
        """
        if case .some(layout) = self.fixed:
            return layout
        return Layout(
            self.wall_padding + random.below(self.side - 2 * self.wall_padding),
            self.door_padding + random.below(self.side - 2 * self.door_padding),
        )

    def draw_start(self, layout: Layout, mut random: Random) -> Vec2:
        """Draws a position that is not inside a wall.

        Args:
            layout: The layout.
            random: The generator.

        Returns:
            The position.
        """
        var out = Vec2(
            random.uniform(self.low(), self.high()),
            random.uniform(self.low(), self.high()),
        )
        var x = self.wall_sides(layout)
        if x[0] <= out[0] <= x[1] and not self._at_door(out[1], layout):
            if random.uniform() < 0.5:
                out[0] = random.uniform(self.low(), x[0])
            else:
                out[0] = random.uniform(x[1], self.high())
        return out

    def draw_actions(self, angle: Float64, mut random: Random) -> List[Vec2]:
        """Draws the actions of a walk whose direction changes a little at
        every step.

        Args:
            angle: The first direction.
            random: The generator.

        Returns:
            `walk_steps - 1` actions.
        """
        var out = List[Vec2](capacity=self.walk_steps - 1)
        var direction = angle
        for i in range(self.walk_steps - 1):
            if i > 0:
                direction += _von_mises(1.0 / self.angle_noise, random)
            var length = _truncated_normal(
                self.step_mean,
                self.step_std,
                self.step_min,
                self.step_max,
                random,
            )
            out.append(Vec2(cos(direction), sin(direction)) * length)
        return out^

    def draw_trajectory(self, layout: Layout, mut random: Random) -> Trajectory:
        """Draws a trajectory, in some cases one that passes the door.

        Args:
            layout: The layout.
            random: The generator.

        Returns:
            The trajectory.
        """
        if random.uniform() < self.cross_wall_rate:
            return self.draw_crossing(layout, random)
        return Trajectory(
            self.draw_start(layout, random),
            self.draw_actions(random.uniform(0.0, 2.0 * pi), random),
        )

    def draw_crossing(self, layout: Layout, mut random: Random) -> Trajectory:
        """Draws a trajectory that passes the door, by walking from the
        door into both rooms.

        Args:
            layout: The layout.
            random: The generator.

        Returns:
            The trajectory. A wall may still stop it before the door,
            because nothing keeps the walk away from walls.
        """
        var x = self.wall_sides(layout)
        var door = self.door_sides(layout)
        var at_door = Vec2(
            random.uniform(x[0], x[1]),
            _truncated_normal(
                Float64(layout.door), 1.4, door[0], door[1], random
            ),
        )
        var n = self.walk_steps
        var before = 1 + random.below(n - 1)
        # To the left, within 45 degrees, and to the right.
        var angle = pi + random.uniform(-0.25, 0.25) * pi
        var left = self.draw_actions(angle, random)
        var right = self.draw_actions(angle + pi, random)
        var actions = List[Vec2](capacity=n - 1)
        for i in range(before):
            actions.append(-left[before - 1 - i])
        for i in range(1, n - before):
            actions.append(right[i])
        if random.uniform() < 0.5:
            var back = [-actions[n - 2 - i] for i in range(n - 1)]
            actions = back^
            # As in eb_jepa: one more than the actions before the door.
            before = n - before
        var start = at_door
        for i in range(min(before, n - 1)):
            start -= actions[i]
        var low = self.low() + 0.01
        var high = self.high() - 0.01
        return Trajectory(start.clamp(low, high), actions^)

    def positions(self, trajectory: Trajectory, layout: Layout) -> List[Vec2]:
        """Follows a trajectory as `walk()` does.

        Args:
            trajectory: The trajectory.
            layout: The layout.

        Returns:
            The first position and the one after each action.
        """
        var out = List[Vec2](capacity=len(trajectory.actions) + 1)
        var at = trajectory.start
        out.append(at)
        for action in trajectory.actions:
            at = self.walk(at, action, layout)
            out.append(at)
        return out^

    # ---- images

    def render_dot(self, at: Vec2, pixels: Span[mut=True, UInt8, _]):
        """Draws the dot.

        Args:
            at: Its position.
            pixels: The image, `side * side` pixels that are 0.
        """
        # Further from it than this, every pixel is below 1 of 255.
        var radius = self.dot_std * sqrt(2.0 * log(255.0))
        var first = [0, 0]
        var last = [0, 0]
        for axis in range(2):
            first[axis] = Int(max(at[axis] - radius, 0.0))
            last[axis] = min(Int(max(at[axis] + radius, -1.0)), self.side - 1)
        for y in range(first[1], last[1] + 1):
            for x in range(first[0], last[0] + 1):
                var d = Vec2(Float64(x), Float64(y)) - at
                var level = exp(
                    -(d * d).reduce_add() / (2.0 * self.dot_std * self.dot_std)
                )
                pixels[y * self.side + x] = UInt8(255.0 * level)

    def render_walls(self, layout: Layout, pixels: Span[mut=True, UInt8, _]):
        """Draws the walls.

        Args:
            layout: The layout.
            pixels: The image, `side * side` pixels.
        """
        var half = self.wall_width // 2
        var last = self.side - self.border
        for y in range(self.side):
            for x in range(self.side):
                var wall = (
                    abs(x - layout.wall) <= half
                    and abs(y - layout.door) > self.door_space
                )
                var outer = (
                    x == self.border - 1
                    or x == last
                    or y == self.border - 1
                    or y == last
                )
                pixels[y * self.side + x] = 255 if wall or outer else 0

    def render(
        self, at: List[Vec2], layout: Layout
    ) raises TensorError -> Tensor:
        """Observes a dot at some positions.

        Args:
            at: The positions.
            layout: The layout.

        Returns:
            The observations, `(1, 2, T, side, side)`, in `uint8`.

        Raises:
            TensorError: If there are no positions.
        """
        if len(at) == 0:
            raise TensorError(.value, "render: no positions")
        var out = Tensor.empty([1, 2, len(at), self.side, self.side], DT.uint8)
        self._render_into(at, layout, out, 0)
        return out

    def _render_into(
        self, at: List[Vec2], layout: Layout, video: Tensor, index: Int
    ) raises TensorError:
        """Renders into place `index` of `video`, `(B, 2, len(at), side,
        side)`."""
        var size = self.side * self.side
        var n = len(at)
        # SAFETY: `video` has room for 2 images of `size` for each position
        # of each trajectory, and is alive until the last write.
        var images = Span[UInt8, MutUnsafeUntrackedOrigin](
            unsafe_ptr=video.data_ptr().unsafe_offset(index * 2 * n * size),
            length=2 * n * size,
        )
        var walls = List[UInt8](length=size, fill=0)
        self.render_walls(layout, walls)
        for t in range(n):
            var dot = images[t * size : (t + 1) * size]
            dot.fill(0)
            self.render_dot(at[t], dot)
            images[(n + t) * size : (n + t + 1) * size].copy_from(walls)
        _ = video.ndim()

    # ---- data

    def batch(
        self, size: Int, mut random: Random
    ) raises TensorError -> RoomsBatch:
        """Makes training data: a part of each of some new trajectories.

        Args:
            size: The number of trajectories.
            random: The generator.

        Returns:
            The batch.

        Raises:
            TensorError: If `size` is not positive, or `walk_steps` is not more
                than `sample_steps`.
        """
        var t = self.sample_steps
        if size < 1 or not 1 <= t < self.walk_steps:
            raise TensorError(
                .value,
                (
                    t"TwoRooms: {size} trajectories, {t} observations of"
                    t" {self.walk_steps}"
                ),
            )
        var video = Tensor.empty([size, 2, t, self.side, self.side], DT.uint8)
        var actions = List[Float64](length=size * 2 * t, fill=0.0)
        var locations = List[Float64](capacity=size * t * 2)
        var layouts = List[Layout](capacity=size)
        for i in range(size):
            var layout = self.draw_layout(random)
            var trajectory = self.draw_trajectory(layout, random)
            var at = self.positions(trajectory, layout)
            var start = random.below(self.walk_steps - t)
            for j in range(t):
                var action = trajectory.actions[start + j]
                actions[(2 * i) * t + j] = action[0]
                actions[(2 * i + 1) * t + j] = action[1]
                var place = normalize_location(at[start + j])
                locations.append(place[0])
                locations.append(place[1])
            self._render_into(
                List(Span(at)[start : start + t]), layout, video, i
            )
            layouts.append(layout)
        return RoomsBatch(
            video,
            Tensor.from_list(actions, [size, 2, t], DT.float32),
            Tensor.from_list(locations, [size, t, 2], DT.float32),
            layouts^,
        )


struct RoomsEnv(Movable):
    """A dot to be moved from one room to a goal in the other."""

    var rooms: TwoRooms
    """The rules."""
    var layout: Layout
    """The layout of this episode."""
    var at: Vec2
    """The dot's position."""
    var goal: Vec2
    """Where it should go."""
    var _random: Random
    """Draws the episodes and the bounces."""

    comptime REACHED = 4.5
    """An episode succeeds if the dot ends less than this from the
    goal."""

    def __init__(out self, var rooms: TwoRooms, *, seed: Int):
        """Starts the first episode.

        Args:
            rooms: The rules.
            seed: Determines the episodes.
        """
        self.rooms = rooms^
        self._random = Random(seed)
        self.layout = Layout(0, 0)
        self.at = Vec2(0.0)
        self.goal = Vec2(0.0)
        self.reset()

    def reset(mut self):
        """Starts another episode: draws a layout, a start in one room, and
        a goal in the other, both a little away from all walls."""
        ref r = self._random
        self.layout = self.rooms.draw_layout(r)
        var margin = 2.0 * self.rooms.dot_std
        var x = self.rooms.wall_sides(self.layout)
        var low = self.rooms.low() + margin
        var high = Float64(self.rooms.side - 1) - low
        self.at = Vec2(r.uniform(low, x[0] - margin), r.uniform(low, high))
        self.goal = Vec2(r.uniform(x[1] + margin, high), r.uniform(low, high))
        if r.uniform() < 0.5:
            var left = self.at[0]
            self.at[0] = self.goal[0]
            self.goal[0] = left

    def step(mut self, action: Vec2):
        """Moves the dot as `TwoRooms.bump()` does.

        Args:
            action: The displacement.
        """
        var noise = Vec2(self._random.normal(), self._random.normal()) * 0.5
        self.at = self.rooms.bump(self.at, action, self.layout, noise)

    def observe(self) raises TensorError -> Tensor:
        """Observes the dot.

        Returns:
            The normalized observation, `(1, 2, 1, side, side)`.

        Raises:
            TensorError: If it cannot be computed.
        """
        return normalize_video(self.rooms.render([self.at], self.layout))

    def observe_goal(self) raises TensorError -> Tensor:
        """Observes the dot as it would look at the goal.

        Returns:
            The normalized observation, `(1, 2, 1, side, side)`.

        Raises:
            TensorError: If it cannot be computed.
        """
        return normalize_video(self.rooms.render([self.goal], self.layout))

    def distance(self) -> Float64:
        """Measures how far the dot is from the goal.

        Returns:
            The distance in pixels.
        """
        return _length(self.goal - self.at)

    def reached(self) -> Bool:
        """Tells whether the episode would succeed if it ended now.

        Returns:
            Whether `distance()` is less than `REACHED`.
        """
        return self.distance() < Self.REACHED


# ---- helpers


def _sign(x: Float64) -> Float64:
    """The sign of `x`: -1, 0, or 1."""
    return 0.0 if x == 0.0 else copysign(1.0, x)


def _length(v: Vec2) -> Float64:
    """The Euclidean length of `v`."""
    return sqrt((v * v).reduce_add())


def _crossing(at: Vec2, next: Vec2, axis: Int, line: Float64) -> Float64:
    """The other coordinate where the way from `at` to `next` has `line`
    for coordinate `axis`."""
    var d = next - at
    var t = 0.0 if d[axis] == 0.0 else (line - at[axis]) / d[axis]
    return at[1 - axis] + t * d[1 - axis]


def _truncated_normal(
    mean: Float64,
    std: Float64,
    low: Float64,
    high: Float64,
    mut random: Random,
) -> Float64:
    """Draws from a normal distribution until the number is between limits,
    which must not be far out in its tail."""
    while True:
        var x = mean + std * random.normal()
        if low <= x <= high:
            return x


def _von_mises(concentration: Float64, mut random: Random) -> Float64:
    """Draws an angle from the von Mises distribution around 0, by the
    method of Best and Fisher (1979)."""
    var k = concentration
    var tau = 1.0 + sqrt(1.0 + 4.0 * k * k)
    var rho = (tau - sqrt(2.0 * tau)) / (2.0 * k)
    var r = (1.0 + rho * rho) / (2.0 * rho)
    while True:
        var z = cos(pi * random.uniform())
        var f = (1.0 + r * z) / (r + z)
        var c = k * (r - f)
        var u = 1.0 - random.uniform()  # never 0
        if c * (2.0 - c) > u or log(c / u) + 1.0 >= c:
            var angle = acos(clamp(f, -1.0, 1.0))
            return angle if random.uniform() < 0.5 else -angle
