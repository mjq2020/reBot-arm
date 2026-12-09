"""Contact estimator shared by host and SG2002 controllers."""


class ClosingContact:
    """Estimate contact from distinct J7 feedback samples while closing, then holding."""

    def __init__(self, trip_nm, holding_nm, empty_width):
        self.trip_nm = trip_nm
        self.holding_nm = holding_nm
        self.empty_width = empty_width
        self.status = "closing"
        self.hold_width = None
        self.last_stamp = None
        self.load_since = self.stable_since = None
        self.progress_stamp = self.progress_width = None
        self.check_width = self.stable_width = self.unloaded_since = None

    def update(self, stamp, width, closing_torque, last_command, stalled):
        if self.last_stamp is not None:
            dt = stamp - self.last_stamp
            if dt < -0.005:
                raise RuntimeError("J7 feedback timestamp moved backwards")
            if dt < 0.005:
                return
            if dt > 0.2:
                self.load_since = self.stable_since = self.unloaded_since = None
        else:
            last_command = None  # No close command from this phase has reached the arm yet.
        self.last_stamp = stamp
        if width <= self.empty_width:
            self.status = "empty_close"
            return
        if self.hold_width is None:
            if self.progress_width is None or width < self.progress_width - 0.0002:
                self.progress_stamp, self.progress_width = stamp, width
            # Require an outstanding close command. A load at the open pose can
            # come from the preceding arm movement or an opening stop.
            commanded_close = last_command is not None and last_command < width - 0.00005
            if closing_torque >= self.trip_nm and commanded_close:
                if self.load_since is None:
                    self.load_since = stamp
            else:
                self.load_since = None
            if (commanded_close and stalled) or (
                self.load_since is not None and stamp - self.load_since >= 0.2
            ):
                # Latch the already-issued, speed-limited setpoint; never add squeeze.
                self.hold_width = last_command
                self.check_width = width
                self.status = "checking_contact"
            elif stamp - self.progress_stamp >= 1.3:
                self.status = "contact_unconfirmed"
            return

        # The jaws may still be travelling toward the last issued target.
        # Travel outside that interval, or a sustained loss of load, invalidates contact.
        if width < self.hold_width - 0.0005 or width > self.check_width + 0.0005:
            self.status = "contact_unconfirmed"
            return
        if closing_torque < self.holding_nm:
            self.stable_since = None
            if self.unloaded_since is None:
                self.unloaded_since = stamp
            elif stamp - self.unloaded_since >= 0.30:
                self.status = "contact_unconfirmed"
            return
        self.unloaded_since = None
        if self.stable_since is None or abs(width - self.stable_width) > 0.00025:
            self.stable_since, self.stable_width = stamp, width
        elif stamp - self.stable_since >= 0.30:
            self.status = "contact_estimated"
