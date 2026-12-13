import { execFile } from 'child_process';
import { promisify } from 'util';
import { GpuInfo, GPUApiResponse } from '@/types';

const execFileAsync = promisify(execFile);

/**
 * AMD ROCm GPU stats via `rocm-smi --json`, used as a fallback when
 * nvidia-smi is not available. Output is mapped onto the same GpuInfo /
 * GPUApiResponse shape the NVIDIA path returns. Memory is reported in MiB,
 * matching `nvidia-smi ... nounits`.
 *
 * Not tested on real AMD hardware.
 */

type Card = Record<string, unknown>;

function pick(card: Card, ...needles: string[]): string | null {
  for (const key of Object.keys(card)) {
    const low = key.toLowerCase();
    if (needles.every(n => low.includes(n))) {
      const v = card[key];
      return v === null || v === undefined ? null : String(v);
    }
  }
  return null;
}

function num(value: string | null): number {
  if (value === null) return 0;
  // values can look like "(800Mhz)" or "45.0" or "N/A"
  const m = value.replace(/,/g, '').match(/-?\d+(\.\d+)?/);
  return m ? Number(m[0]) : 0;
}

function cardIndex(key: string): number {
  const m = key.match(/(\d+)$/);
  return m ? parseInt(m[1], 10) : 0;
}

export function parseRocmSmiJson(text: string): GpuInfo[] {
  // rocm-smi sometimes prints warnings before the JSON
  const start = text.indexOf('{');
  if (start < 0) return [];
  let data: unknown;
  try {
    data = JSON.parse(text.slice(start));
  } catch {
    return [];
  }
  if (!data || typeof data !== 'object') return [];
  const obj = data as Record<string, unknown>;
  const gpus: GpuInfo[] = [];
  for (const key of Object.keys(obj).sort((a, b) => cardIndex(a) - cardIndex(b))) {
    if (!/^card\d+$/i.test(key)) continue;
    const card = obj[key];
    if (!card || typeof card !== 'object') continue;
    const c = card as Card;

    const name =
      pick(c, 'card series') || pick(c, 'card model') || pick(c, 'device name') || 'AMD GPU';
    const totalB = num(pick(c, 'vram total memory'));
    const usedB = num(pick(c, 'vram total used memory') ?? pick(c, 'vram used memory'));
    const totalMiB = Math.round(totalB / (1024 * 1024));
    const usedMiB = Math.round(usedB / (1024 * 1024));
    const gfxUse = num(pick(c, 'gpu use'));
    const memUse = num(pick(c, 'gpu memory use') ?? pick(c, 'memory use'));

    gpus.push({
      index: cardIndex(key),
      name: name.trim(),
      driverVersion: pick(c, 'driver version') || 'ROCm',
      temperature: Math.round(
        num(pick(c, 'temperature', 'edge') ?? pick(c, 'temperature', 'junction') ?? pick(c, 'temperature')),
      ),
      utilization: {
        gpu: Math.round(gfxUse),
        memory:
          memUse > 0 ? Math.round(memUse) : totalMiB > 0 ? Math.round((usedMiB / totalMiB) * 100) : 0,
      },
      memory: {
        total: totalMiB,
        free: Math.max(0, totalMiB - usedMiB),
        used: usedMiB,
      },
      power: {
        draw: num(
          pick(c, 'average graphics package power') ??
            pick(c, 'current socket graphics package power') ??
            pick(c, 'power'),
        ),
        limit: num(pick(c, 'max graphics package power') ?? pick(c, 'power cap')),
      },
      clocks: {
        graphics: Math.round(num(pick(c, 'sclk'))),
        memory: Math.round(num(pick(c, 'mclk'))),
      },
      fan: {
        speed: Math.round(num(pick(c, 'fan speed', '%') ?? pick(c, 'fan speed'))),
      },
    });
  }
  return gpus;
}

const ROCM_SMI_ARGS = [
  '--showproductname',
  '--showmeminfo',
  'vram',
  '--showuse',
  '--showtemp',
  '--showpower',
  '--showfan',
  '--showclocks',
  '--json',
];

/** Returns the GPU response for AMD cards, or null if rocm-smi is missing or reports nothing. */
export async function getRocmGpuInfo(): Promise<GPUApiResponse | null> {
  const candidates = ['rocm-smi', '/opt/rocm/bin/rocm-smi'];
  for (const bin of candidates) {
    try {
      const { stdout } = await execFileAsync(bin, ROCM_SMI_ARGS, { timeout: 10000 });
      const gpus = parseRocmSmiJson(stdout);
      if (gpus.length > 0) {
        return { hasNvidiaSmi: false, hasRocmSmi: true, isMac: false, gpus };
      }
    } catch {
      // try the next location
    }
  }
  return null;
}
