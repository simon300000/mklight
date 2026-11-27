import { ChevronRight } from 'lucide-react'
import { useState, type ReactNode } from 'react'
import { cn } from '@/lib/utils'

/** A collapsed group of rarely used rows ("Advanced"): a small chevron
 *  button that shows its children; closed by default. */
export function Disclosure({ label, children, defaultOpen = false, className, testId }: { label: string; children: ReactNode; defaultOpen?: boolean; className?: string; testId?: string }) {
  const [open, setOpen] = useState(defaultOpen)
  return (
    <div className={className} data-testid={testId}>
      <button
        type="button"
        aria-expanded={open}
        className="flex items-center gap-1 py-[3px] text-[12px] text-secondary hover:text-label"
        onClick={() => setOpen(!open)}
      >
        <ChevronRight className={cn('size-3 shrink-0 transition-transform', open && 'rotate-90')} aria-hidden />
        {label}
      </button>
      {open && children}
    </div>
  )
}
