
#include "contiki.h"
#include "lib/random.h"
#include "net/ipv6/simple-udp.h"
#include "net/netstack.h"
#include "net/routing/routing.h"
#include "network-attacks.h"
#include "net/routing/rpl-lite/rpl.h"

#include "sys/log.h"
#define LOG_MODULE "App"
#define LOG_LEVEL LOG_LEVEL_WARN

#define PUERTO_NODO 8765
#define PUERTO_ROUTER 5678


uint16_t app_interval_ms = 1000;
bool app_dao_flood = false; 
bool app_dead = false; 

static struct simple_udp_connection udp;

static enum netstack_ip_action
entra(void)
{
  return app_dead ? NETSTACK_IP_DROP : NETSTACK_IP_PROCESS;
}

static enum netstack_ip_action
sale(const linkaddr_t *destino)
{
  return app_dead ? NETSTACK_IP_DROP : NETSTACK_IP_PROCESS;
}

static struct netstack_ip_packet_processor apagado = { .process_input = entra, .process_output = sale };

PROCESS(cliente, "Nodo");
AUTOSTART_PROCESSES(&cliente);

PROCESS_THREAD(cliente, ev, data)
{
  static struct etimer reloj;
  static uint32_t cuenta;
  uip_ipaddr_t router;

  PROCESS_BEGIN();
  network_attacks_init();
  netstack_ip_packet_processor_add(&apagado);
  simple_udp_register(&udp, PUERTO_NODO, NULL, PUERTO_ROUTER, NULL);
  etimer_set(&reloj, CLOCK_SECOND + random_rand() % CLOCK_SECOND);
  while(1) {
    PROCESS_WAIT_EVENT_UNTIL(etimer_expired(&reloj));
    if(NETSTACK_ROUTING.node_is_reachable() && NETSTACK_ROUTING.get_root_ipaddr(&router)) {
      simple_udp_sendto(&udp, &cuenta, sizeof(cuenta), &router);
      cuenta++;
    }
    if(app_dao_flood && NETSTACK_ROUTING.node_is_reachable()) {
      rpl_icmp6_dao_output(curr_instance.default_lifetime);
    }
    etimer_set(&reloj, (clock_time_t)app_interval_ms * (900 + random_rand() % 201) / 1000 * CLOCK_SECOND / 1000);
  }
  PROCESS_END();
}
