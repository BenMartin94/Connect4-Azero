IMAGE ?= ac4zero:latest
CONTAINER ?= ac4zero
PLATFORM ?= linux/amd64

.PHONY: build run stop logs rebuild

build:
	docker build --platform $(PLATFORM) -t $(IMAGE) .

run:
	docker run --platform $(PLATFORM) --rm -p 8000:8000 --name $(CONTAINER) $(IMAGE)

stop:
	-@docker stop $(CONTAINER) 2>/dev/null || true

logs:
	docker logs -f $(CONTAINER)

rebuild: stop build run

