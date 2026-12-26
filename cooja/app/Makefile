CONTIKI_PROJECT = udp-client udp-server
all: $(CONTIKI_PROJECT)

# Cooja compila con un entorno propio, sin HOME ni CONTIKI: por eso la ruta es relativa (~/redes/base/app y ~/redes/w0/app).
CONTIKI = ../../contiki-ng
# Que un aviso de un compilador más nuevo no detenga la compilación.
WERROR ?= 0
MODULES_REL += ../network-attacks

include $(CONTIKI)/Makefile.include
