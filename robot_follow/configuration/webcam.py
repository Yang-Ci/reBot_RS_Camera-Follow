"""Fixed-camera speed limits shared by the web server and the servo."""

WEBCAM_SPEEDS = {'fine': .05, 'slow': .10, 'medium': .15, 'fast': .20}
WEBCAM_DEFAULT_SPEED = 'slow'
WEBCAM_MAX_VELOCITY = max(WEBCAM_SPEEDS.values())
WEBCAM_GAIN = 1.5
