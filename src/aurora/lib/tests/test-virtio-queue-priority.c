/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#undef NDEBUG
#include <errno.h>
#include <stdio.h>
#include <string.h>
#include "agx_device_virtio.h"
#include "vdrm.h"
#include "asahi_proto.h"

/* virglrenderer fails a guest's whole context when asked for a queue above
 * MEDIUM, so agx_virtio_simple_ioctl() must refuse one without sending it. The
 * host is mocked: it answers every request with queue 7. */
#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x);               \
         return 1;                                                             \
      }                                                                        \
   } while (0)

static unsigned sent;

static int
host_answers(struct vdrm_device *vdrm, uintptr_t *fence)
{
   const struct vdrm_ccmd_req *req = (const void *)vdrm->reqbuf;
   struct asahi_ccmd_ioctl_simple_rsp *rsp =
      (void *)&vdrm->rsp_mem[req->rsp_off];
   const struct drm_asahi_queue_create answer = {.queue_id = 7};

   sent++;
   rsp->ret = 0;
   memcpy(rsp->payload, &answer, sizeof(answer));
   vdrm->shmem->seqno = req->seqno;
   vdrm->reqbuf_len = vdrm->reqbuf_cnt = 0;
   return 0;
}

static void
wait_fence(struct vdrm_device *vdrm, uintptr_t fence)
{
}

int
main(void)
{
   static const struct vdrm_device_funcs funcs = {
      .flush_locked = host_answers,
      .wait_fence = wait_fence,
   };
   static uint64_t rsp_mem[512];
   struct vdrm_shmem shmem = {0};
   struct vdrm_device vdrm = {
      .funcs = &funcs,
      .shmem = &shmem,
      .rsp_mem = (uint8_t *)rsp_mem,
      .rsp_mem_len = sizeof(rsp_mem),
   };
   struct agx_device dev = {
      .is_virtio = true,
      .vdrm = &vdrm,
      .ops.simple_ioctl = agx_virtio_simple_ioctl,
   };

   simple_mtx_init(&vdrm.rsp_lock, mtx_plain);
   simple_mtx_init(&vdrm.eb_lock, mtx_plain);

   for (unsigned priority = DRM_ASAHI_PRIORITY_LOW;
        priority <= DRM_ASAHI_PRIORITY_REALTIME; ++priority) {
      const bool offered = priority <= DRM_ASAHI_PRIORITY_MEDIUM;
      struct drm_asahi_queue_create create = {.priority = priority};

      sent = 0;
      errno = 0;
      const int ret =
         dev.ops.simple_ioctl(&dev, DRM_IOCTL_ASAHI_QUEUE_CREATE, &create);
      CHECK(ret == (offered ? 0 : -1));
      CHECK(errno == (offered ? 0 : EACCES));
      CHECK(sent == (offered ? 1 : 0));
      CHECK(create.queue_id == (offered ? 7 : 0));
   }

   /* Gallium asks for a HIGH queue in every screen. */
   sent = 0;
   CHECK(!agx_probe_high_priority(&dev));
   CHECK(sent == 0);

   puts("virtio queue priority: PASS");
   return 0;
}
