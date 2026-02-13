/**
 * Controls and WebSocket handling for the SLAM simulator.
 */

class SimulatorController {
    constructor() {
        this.ws = null;
        this.reconnectAttempts = 0;
        this.maxReconnectAttempts = 10;
        this.reconnectDelay = 1000;

        this.setupControls();
        this.connect();
    }

    connect() {
        const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
        const wsUrl = `${protocol}//${window.location.host}/ws`;

        this.ws = new WebSocket(wsUrl);

        this.ws.onopen = () => {
            console.log('WebSocket connected');
            this.reconnectAttempts = 0;
            this.updateConnectionStatus(true);
            this.requestParams();
        };

        this.ws.onclose = () => {
            console.log('WebSocket disconnected');
            this.updateConnectionStatus(false);
            this.scheduleReconnect();
        };

        this.ws.onerror = (error) => {
            console.error('WebSocket error:', error);
        };

        this.ws.onmessage = (event) => {
            const data = JSON.parse(event.data);
            this.handleMessage(data);
        };
    }

    scheduleReconnect() {
        if (this.reconnectAttempts < this.maxReconnectAttempts) {
            this.reconnectAttempts++;
            console.log(`Reconnecting in ${this.reconnectDelay}ms (attempt ${this.reconnectAttempts})`);
            setTimeout(() => this.connect(), this.reconnectDelay);
        }
    }

    updateConnectionStatus(connected) {
        const statusEl = document.getElementById('connection-status');
        if (connected) {
            statusEl.textContent = 'Connected';
            statusEl.className = 'connected';
        } else {
            statusEl.textContent = 'Disconnected';
            statusEl.className = 'disconnected';
        }
    }

    send(data) {
        if (this.ws && this.ws.readyState === WebSocket.OPEN) {
            this.ws.send(JSON.stringify(data));
        }
    }

    handleMessage(data) {
        switch (data.type) {
            case 'environment':
                if (renderer) {
                    renderer.setEnvironment(data.data);
                }
                break;

            case 'state':
                if (renderer) {
                    renderer.setState(data.data);
                }
                this.updateStats(data.data);
                break;

            case 'params':
                this.updateParamUI(data.data);
                break;
        }
    }

    updateStats(state) {
        // Update time
        document.getElementById('sim-time').textContent =
            `Time: ${state.time.toFixed(2)}s`;

        // Update landmark count
        const totalLandmarks = state.landmarks_true.length;
        const mappedLandmarks = state.landmarks_estimated.length;
        document.getElementById('landmark-count').textContent =
            `Landmarks: ${mappedLandmarks}/${totalLandmarks}`;

        // Calculate position error
        const truePose = state.true_pose;
        const estPose = state.estimated_pose;
        const posError = Math.sqrt(
            Math.pow(truePose.x - estPose.x, 2) +
            Math.pow(truePose.y - estPose.y, 2)
        );
        document.getElementById('position-error').textContent =
            posError.toFixed(3);

        // Calculate heading error
        let headingError = Math.abs(truePose.theta - estPose.theta);
        while (headingError > Math.PI) headingError -= 2 * Math.PI;
        headingError = Math.abs(headingError) * 180 / Math.PI;
        document.getElementById('heading-error').textContent =
            `${headingError.toFixed(1)}°`;
    }

    updateParamUI(params) {
        for (const [name, value] of Object.entries(params)) {
            const input = document.getElementById(name);
            const valueSpan = document.getElementById(`${name}-value`);

            if (input) {
                input.value = value;
            }
            if (valueSpan) {
                valueSpan.textContent = this.formatValue(name, value);
            }
        }
    }

    formatValue(name, value) {
        if (name === 'speed') return `${value.toFixed(1)}x`;
        if (name === 'sensor_fov') return `${Math.round(value)}`;
        if (name.includes('noise')) return value.toFixed(2);
        return value.toFixed(1);
    }

    requestParams() {
        this.send({ type: 'get_params' });
    }

    setupControls() {
        // Simulation control buttons
        document.getElementById('btn-play').addEventListener('click', () => {
            this.send({ type: 'control', action: 'play' });
        });

        document.getElementById('btn-pause').addEventListener('click', () => {
            this.send({ type: 'control', action: 'pause' });
        });

        document.getElementById('btn-step').addEventListener('click', () => {
            this.send({ type: 'control', action: 'step' });
        });

        document.getElementById('btn-reset').addEventListener('click', () => {
            this.send({ type: 'control', action: 'reset' });
        });

        // Parameter sliders
        const paramInputs = [
            'speed', 'sensor_range', 'sensor_fov',
            'sensor_noise_range', 'sensor_noise_bearing',
            'base_velocity', 'motion_noise_v', 'motion_noise_omega'
        ];

        for (const name of paramInputs) {
            const input = document.getElementById(name);
            const valueSpan = document.getElementById(`${name}-value`);

            if (input) {
                input.addEventListener('input', () => {
                    const value = parseFloat(input.value);
                    if (valueSpan) {
                        valueSpan.textContent = this.formatValue(name, value);
                    }
                    this.send({ type: 'set_param', name, value });
                });
            }
        }

        // Display option checkboxes
        const displayOptions = [
            { id: 'show-true-pose', option: 'showTruePose' },
            { id: 'show-estimated-pose', option: 'showEstimatedPose' },
            { id: 'show-true-trajectory', option: 'showTrueTrajectory' },
            { id: 'show-estimated-trajectory', option: 'showEstimatedTrajectory' },
            { id: 'show-uncertainty', option: 'showUncertainty' },
            { id: 'show-sensor-fov', option: 'showSensorFov' },
            { id: 'show-true-landmarks', option: 'showTrueLandmarks' }
        ];

        for (const { id, option } of displayOptions) {
            const checkbox = document.getElementById(id);
            if (checkbox) {
                checkbox.addEventListener('change', () => {
                    if (renderer) {
                        renderer.setOption(option, checkbox.checked);
                    }
                });
            }
        }

        // Keyboard shortcuts
        document.addEventListener('keydown', (e) => {
            // Ignore if typing in an input
            if (e.target.tagName === 'INPUT') return;

            switch (e.key) {
                case ' ':
                    e.preventDefault();
                    this.send({ type: 'control', action: 'play' });
                    break;
                case 'p':
                    this.send({ type: 'control', action: 'pause' });
                    break;
                case 's':
                    this.send({ type: 'control', action: 'step' });
                    break;
                case 'r':
                    this.send({ type: 'control', action: 'reset' });
                    break;
            }
        });
    }
}

// Initialize controller when DOM is ready
let controller = null;

function initController() {
    controller = new SimulatorController();
}

if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initController);
} else {
    initController();
}
