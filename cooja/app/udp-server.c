
#include "contiki.h"
#include "net/ipv6/simple-udp.h"
#include "net/netstack.h"
#include "net/routing/routing.h"
#include "network-attacks.h"

#define PUERTO_NODO 8765
#define PUERTO_ROUTER 5678

static struct simple_udp_connection udp;
uint32_t app_recibidos = 0;

static void
llega(struct simple_udp_connection *c, const uip_ipaddr_t *de, uint16_t puerto_de, const uip_ipaddr_t *a, uint16_t puerto_a, const uint8_t *datos, uint16_t n)
{
  app_recibidos++;
}

PROCESS(servidor, "Router de borde");
AUTOSTART_PROCESSES(&servidor);

PROCESS_THREAD(servidor, ev, data)
{
  PROCESS_BEGIN();
  network_attacks_init();
  NETSTACK_ROUTING.root_start();
  simple_udp_register(&udp, PUERTO_ROUTER, NULL, PUERTO_NODO, llega);
  PROCESS_END();
}
