IMAGE ?= ac4zero:latest
CONTAINER ?= ac4zero

.PHONY: build run stop logs rebuild

build:
	docker build -t $(IMAGE) .

run:
	docker run --rm -p 8000:8000 --name $(CONTAINER) $(IMAGE)

stop:
	-@docker stop $(CONTAINER) 2>/dev/null || true

logs:
	docker logs -f $(CONTAINER)

rebuild: stop build run

