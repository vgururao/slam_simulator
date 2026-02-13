/**
 * Canvas rendering for the SLAM simulator.
 */

class SLAMRenderer {
    constructor(canvasId) {
        this.canvas = document.getElementById(canvasId);
        this.ctx = this.canvas.getContext('2d');

        // Environment data
        this.environment = null;

        // Current state
        this.state = null;

        // Display options
        this.options = {
            showTruePose: true,
            showEstimatedPose: true,
            showTrueTrajectory: true,
            showEstimatedTrajectory: true,
            showUncertainty: true,
            showSensorFov: true,
            showTrueLandmarks: true
        };

        // Colors
        this.colors = {
            background: '#0f0f23',
            grid: '#1a1a3e',
            obstacle: '#3d3d5c',
            obstacleStroke: '#5a5a7a',
            boundary: '#4a4a6a',
            truePose: '#2196F3',
            estimatedPose: '#4CAF50',
            trueLandmark: '#FF5722',
            estimatedLandmark: '#9C27B0',
            trueTrajectory: '#2196F3',
            estimatedTrajectory: '#4CAF50',
            uncertainty: 'rgba(156, 39, 176, 0.3)',
            sensorFov: 'rgba(33, 150, 243, 0.15)'
        };

        // Scale and offset for world-to-screen transform
        this.scale = 1;
        this.offsetX = 0;
        this.offsetY = 0;
        this.padding = 40;

        // Handle resize
        this.resize();
        window.addEventListener('resize', () => this.resize());
    }

    resize() {
        const container = this.canvas.parentElement;
        const rect = container.getBoundingClientRect();

        // Account for legend height
        const legendHeight = 50;
        this.canvas.width = rect.width - 20;
        this.canvas.height = rect.height - legendHeight - 20;

        this.updateTransform();
        this.render();
    }

    updateTransform() {
        if (!this.environment) return;

        const mapWidth = this.environment.width;
        const mapHeight = this.environment.height;

        // Calculate scale to fit map in canvas with padding
        const availWidth = this.canvas.width - 2 * this.padding;
        const availHeight = this.canvas.height - 2 * this.padding;

        this.scale = Math.min(availWidth / mapWidth, availHeight / mapHeight);

        // Center the map
        this.offsetX = (this.canvas.width - mapWidth * this.scale) / 2;
        this.offsetY = (this.canvas.height - mapHeight * this.scale) / 2;
    }

    worldToScreen(x, y) {
        // Flip Y axis (world Y up, screen Y down)
        return {
            x: this.offsetX + x * this.scale,
            y: this.canvas.height - this.offsetY - y * this.scale
        };
    }

    screenToWorld(sx, sy) {
        return {
            x: (sx - this.offsetX) / this.scale,
            y: (this.canvas.height - sy - this.offsetY) / this.scale
        };
    }

    setEnvironment(env) {
        this.environment = env;
        this.updateTransform();
        this.render();
    }

    setState(state) {
        this.state = state;
        this.render();
    }

    setOption(name, value) {
        this.options[name] = value;
        this.render();
    }

    render() {
        const ctx = this.ctx;
        const w = this.canvas.width;
        const h = this.canvas.height;

        // Clear
        ctx.fillStyle = this.colors.background;
        ctx.fillRect(0, 0, w, h);

        if (!this.environment) return;

        // Draw grid
        this.drawGrid();

        // Draw boundary
        this.drawBoundary();

        // Draw obstacles
        this.drawObstacles();

        if (!this.state) return;

        // Draw trajectories
        if (this.options.showTrueTrajectory) {
            this.drawTrajectory(this.state.trajectory_true, this.colors.trueTrajectory, false);
        }
        if (this.options.showEstimatedTrajectory) {
            this.drawTrajectory(this.state.trajectory_estimated, this.colors.estimatedTrajectory, true);
        }

        // Draw sensor FOV
        if (this.options.showSensorFov && this.options.showTruePose) {
            this.drawSensorFov();
        }

        // Draw landmarks
        if (this.options.showTrueLandmarks) {
            this.drawTrueLandmarks();
        }
        this.drawEstimatedLandmarks();

        // Draw robot poses
        if (this.options.showEstimatedPose) {
            this.drawRobot(
                this.state.estimated_pose,
                this.colors.estimatedPose,
                false  // outlined
            );
        }
        if (this.options.showTruePose) {
            this.drawRobot(
                this.state.true_pose,
                this.colors.truePose,
                true  // filled
            );
        }

        // Draw pose uncertainty ellipse
        if (this.options.showUncertainty && this.options.showEstimatedPose) {
            this.drawPoseUncertainty();
        }
    }

    drawGrid() {
        const ctx = this.ctx;
        ctx.strokeStyle = this.colors.grid;
        ctx.lineWidth = 0.5;

        // Draw 1-unit grid
        for (let x = 0; x <= this.environment.width; x++) {
            const p1 = this.worldToScreen(x, 0);
            const p2 = this.worldToScreen(x, this.environment.height);
            ctx.beginPath();
            ctx.moveTo(p1.x, p1.y);
            ctx.lineTo(p2.x, p2.y);
            ctx.stroke();
        }

        for (let y = 0; y <= this.environment.height; y++) {
            const p1 = this.worldToScreen(0, y);
            const p2 = this.worldToScreen(this.environment.width, y);
            ctx.beginPath();
            ctx.moveTo(p1.x, p1.y);
            ctx.lineTo(p2.x, p2.y);
            ctx.stroke();
        }
    }

    drawBoundary() {
        const ctx = this.ctx;
        const env = this.environment;

        const p1 = this.worldToScreen(0, 0);
        const p2 = this.worldToScreen(env.width, env.height);

        ctx.strokeStyle = this.colors.boundary;
        ctx.lineWidth = 2;
        ctx.strokeRect(p1.x, p2.y, p2.x - p1.x, p1.y - p2.y);
    }

    drawObstacles() {
        const ctx = this.ctx;

        for (const obstacle of this.environment.obstacles) {
            ctx.beginPath();
            const vertices = obstacle.vertices;

            if (vertices.length < 3) continue;

            const first = this.worldToScreen(vertices[0][0], vertices[0][1]);
            ctx.moveTo(first.x, first.y);

            for (let i = 1; i < vertices.length; i++) {
                const p = this.worldToScreen(vertices[i][0], vertices[i][1]);
                ctx.lineTo(p.x, p.y);
            }

            ctx.closePath();
            ctx.fillStyle = this.colors.obstacle;
            ctx.fill();
            ctx.strokeStyle = this.colors.obstacleStroke;
            ctx.lineWidth = 1;
            ctx.stroke();
        }
    }

    drawTrajectory(trajectory, color, dashed) {
        if (!trajectory || trajectory.length < 2) return;

        const ctx = this.ctx;
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.5;

        if (dashed) {
            ctx.setLineDash([5, 3]);
        } else {
            ctx.setLineDash([]);
        }

        ctx.beginPath();
        const first = this.worldToScreen(trajectory[0][0], trajectory[0][1]);
        ctx.moveTo(first.x, first.y);

        // Sample trajectory if too long
        const maxPoints = 500;
        const step = Math.max(1, Math.floor(trajectory.length / maxPoints));

        for (let i = step; i < trajectory.length; i += step) {
            const p = this.worldToScreen(trajectory[i][0], trajectory[i][1]);
            ctx.lineTo(p.x, p.y);
        }

        // Always include last point
        const last = this.worldToScreen(
            trajectory[trajectory.length - 1][0],
            trajectory[trajectory.length - 1][1]
        );
        ctx.lineTo(last.x, last.y);

        ctx.stroke();
        ctx.setLineDash([]);
    }

    drawRobot(pose, color, filled) {
        const ctx = this.ctx;
        const p = this.worldToScreen(pose.x, pose.y);
        const radius = this.state.robot_radius * this.scale;

        // Draw robot circle
        ctx.beginPath();
        ctx.arc(p.x, p.y, radius, 0, 2 * Math.PI);

        if (filled) {
            ctx.fillStyle = color;
            ctx.fill();
        } else {
            ctx.strokeStyle = color;
            ctx.lineWidth = 2;
            ctx.stroke();
        }

        // Draw heading indicator
        const headingLength = radius * 1.5;
        const headX = p.x + headingLength * Math.cos(-pose.theta);
        const headY = p.y + headingLength * Math.sin(-pose.theta);

        ctx.beginPath();
        ctx.moveTo(p.x, p.y);
        ctx.lineTo(headX, headY);
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        ctx.stroke();

        // Draw arrowhead
        const arrowSize = 6;
        const angle = -pose.theta;
        ctx.beginPath();
        ctx.moveTo(headX, headY);
        ctx.lineTo(
            headX - arrowSize * Math.cos(angle - 0.4),
            headY - arrowSize * Math.sin(angle - 0.4)
        );
        ctx.moveTo(headX, headY);
        ctx.lineTo(
            headX - arrowSize * Math.cos(angle + 0.4),
            headY - arrowSize * Math.sin(angle + 0.4)
        );
        ctx.stroke();
    }

    drawSensorFov() {
        if (!this.state) return;

        const ctx = this.ctx;
        const pose = this.state.true_pose;
        const p = this.worldToScreen(pose.x, pose.y);
        const range = this.state.sensor_range * this.scale;
        const fov = this.state.sensor_fov;

        ctx.beginPath();
        ctx.moveTo(p.x, p.y);

        const startAngle = -pose.theta - fov / 2;
        const endAngle = -pose.theta + fov / 2;

        ctx.arc(p.x, p.y, range, startAngle, endAngle);
        ctx.closePath();

        ctx.fillStyle = this.colors.sensorFov;
        ctx.fill();
    }

    drawTrueLandmarks() {
        const ctx = this.ctx;

        for (const lm of this.state.landmarks_true) {
            const p = this.worldToScreen(lm.x, lm.y);

            ctx.beginPath();
            ctx.arc(p.x, p.y, 5, 0, 2 * Math.PI);
            ctx.fillStyle = this.colors.trueLandmark;
            ctx.fill();
        }
    }

    drawEstimatedLandmarks() {
        const ctx = this.ctx;

        for (const lm of this.state.landmarks_estimated) {
            const p = this.worldToScreen(lm.x, lm.y);

            // Draw uncertainty ellipse
            if (this.options.showUncertainty) {
                this.drawCovarianceEllipse(
                    lm.x, lm.y,
                    lm.cov_xx, lm.cov_xy, lm.cov_yy,
                    this.colors.uncertainty
                );
            }

            // Draw landmark point
            ctx.beginPath();
            ctx.arc(p.x, p.y, 4, 0, 2 * Math.PI);
            ctx.fillStyle = this.colors.estimatedLandmark;
            ctx.fill();
        }
    }

    drawPoseUncertainty() {
        const pose = this.state.estimated_pose;
        const cov = this.state.pose_covariance;

        this.drawCovarianceEllipse(
            pose.x, pose.y,
            cov.xx, cov.xy, cov.yy,
            'rgba(76, 175, 80, 0.3)'
        );
    }

    drawCovarianceEllipse(x, y, cov_xx, cov_xy, cov_yy, color) {
        const ctx = this.ctx;
        const center = this.worldToScreen(x, y);

        // Compute eigenvalues and eigenvectors
        const trace = cov_xx + cov_yy;
        const det = cov_xx * cov_yy - cov_xy * cov_xy;
        const discriminant = Math.sqrt(Math.max(0, trace * trace / 4 - det));

        const lambda1 = trace / 2 + discriminant;
        const lambda2 = trace / 2 - discriminant;

        if (lambda1 <= 0 || lambda2 <= 0) return;

        // Eigenvector for lambda1
        let angle;
        if (Math.abs(cov_xy) > 1e-10) {
            angle = Math.atan2(lambda1 - cov_xx, cov_xy);
        } else {
            angle = cov_xx >= cov_yy ? 0 : Math.PI / 2;
        }

        // 2-sigma ellipse
        const nStd = 2;
        const a = nStd * Math.sqrt(lambda1) * this.scale;
        const b = nStd * Math.sqrt(lambda2) * this.scale;

        ctx.save();
        ctx.translate(center.x, center.y);
        ctx.rotate(-angle);  // Negative because Y is flipped

        ctx.beginPath();
        ctx.ellipse(0, 0, a, b, 0, 0, 2 * Math.PI);
        ctx.fillStyle = color;
        ctx.fill();

        ctx.restore();
    }
}

// Global renderer instance
let renderer = null;

function initRenderer() {
    renderer = new SLAMRenderer('slam-canvas');
}

// Initialize when DOM is ready
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initRenderer);
} else {
    initRenderer();
}
