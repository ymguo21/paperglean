# Robust Control of Quadrotors in Gusty Wind

*Abstract*—We design a controller that keeps a quadrotor on its path in gusts up to ten meters per second, and we test it outdoors.

## I. INTRODUCTION

Small drones drift in wind. Existing controllers assume calm air, so their tracking error grows quickly in gusts.

### A. Related Approaches

Disturbance observers estimate the wind force online.

## II. METHOD

We add a learned wind model to a standard cascaded controller.

### A. Wind Model

A small network maps recent accelerations to a force estimate.

### B. Controller

The estimate is fed forward to the attitude loop.

## III. EXPERIMENTS

Outdoor flights in gusty weather halve the tracking error.

## IV. CONCLUSIONS AND FUTURE WORK

A learned feed-forward term makes small drones usable in wind.
