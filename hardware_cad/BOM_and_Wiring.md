# Bill of Materials (BOM) — 2-DOF ESP32-CAM Turret Subsystem

> **Note:** Excludes the existing CPU-only host computer (edge station).

| Component | Specification / Model | Qty | Cost (USD) |
| :--- | :--- | :---: | :---: |
| Vision Node (Node 1) | AI-Thinker ESP32-CAM + OV2640/OV3660 (4 MB PSRAM) | 1 | $5.50 |
| PTZ Controller (Node 2) | ESP32-WROOM-32 DevKit V1 | 1 | $4.20 |
| I2C PWM Driver | NXP PCA9685 (16-channel, 12-bit, 166.7 Hz carrier) | 1 | $2.80 |
| Pan Servo | Tower Pro MG995 metal gear (10.0 kgf·cm / 0.981 N·m @ 4.8 V) | 1 | $4.50 |
| Tilt Micro-Servo | Tower Pro MG90S metal gear (2.2 kgf·cm / 0.216 N·m @ 4.8 V) | 1 | $2.20 |
| 3D-Printed Chassis | 6 FDM PLA/PETG parts (140 g, 40% gyroid infill, 0.2 mm layer) | 1 set | $3.50 |
| Dedicated Servo Power | Regulated 5 V / 3 A DC supply (common star ground) | 1 | $6.00 |
| Fasteners & Harness | M3/M4 screws, jumper harness, DC barrel jack | 1 set | $2.00 |
| **Total** | **Wireless Capture & 2-DOF Actuation Subsystem** | | **$30.70** |

## 3D-Printable STL Parts (`hardware_cad/stl/`)
1. `base_plate.stl` — Mounting base plate (96.0 × 78.0 × 12.0 mm)
2. `camera_cradle.stl` — Tilting ESP32-CAM cradle (35.4 × 23.1 × 48.4 mm)
3. `horn.stl` — Splined servo coupling disc (58.0 × 58.0 × 3.7 mm)
4. `pan_servo_cage.stl` — MG995 pan servo housing (72.0 × 56.0 × 51.7 mm)
5. `servo_holder.stl` — MG90S tilt micro-servo bracket (53.6 × 14.0 × 31.6 mm)
6. `tilt_yoke_base.stl` — Vertical articulation yoke (97.4 × 48.0 × 52.0 mm)
