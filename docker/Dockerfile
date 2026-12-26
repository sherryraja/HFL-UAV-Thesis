# file: docker/Dockerfile
# syntax=docker/dockerfile:1
FROM osrf/ros:humble-desktop

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-pip python3-colcon-common-extensions git vim curl \
 && rm -rf /var/lib/apt/lists/*

# requirements.txt lives at docker/requirements.txt in your project
COPY docker/requirements.txt /tmp/requirements.txt
RUN pip3 install --no-cache-dir -r /tmp/requirements.txt

WORKDIR /ws
